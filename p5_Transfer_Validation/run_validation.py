"""Reproduce the paired eleven-sample validation with clean-source RF resources."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import LeaveOneOut, train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import explained_variance_score, mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ALIASES = {"speed":"v", "time":"t", "ratio":"r"}
TARGET = "AdsSTP"

def preprocess_source(frame):
    imputed = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(frame),
                           columns=frame.columns, index=frame.index)
    transformed = imputed.copy()
    methods = {}
    for col in frame:
        s = imputed[col]
        methods[col] = "identity"
        if abs(skew(s)) <= 0.5:
            continue
        minimum = s.min()
        if minimum <= 0:
            offset = 1e-10 if minimum > -1e-10 else abs(minimum) + 1e-10
        else:
            offset = max(0, s.quantile(.25)*.01)
        a = np.log1p(s + offset)
        transformed[col] = a
        methods[col] = f"log1p(x+{offset})"
        if abs(kurtosis(a) - kurtosis(s)) > 5 and minimum <= 0:
            transformed[col] = np.sqrt(s + abs(minimum) + 1e-10)
            methods[col] = f"sqrt(x+{abs(minimum)+1e-10})"
    scaler = RobustScaler(quantile_range=(25,75))
    processed = pd.DataFrame(scaler.fit_transform(transformed), columns=frame.columns, index=frame.index)
    return processed, methods

def train_source(frame, location):
    processed, methods=preprocess_source(frame)
    X=processed.drop(columns=TARGET)
    raw_y=processed[TARGET].to_numpy()
    secondary_log=bool(abs(skew(raw_y)) > .5)
    y=np.log1p(raw_y + abs(np.min(raw_y))+1e-10) if secondary_log and np.min(raw_y)<=0 else (np.log1p(raw_y) if secondary_log else raw_y)
    w=np.exp(-2*frame.drop(columns=TARGET).isna().mean(axis=1))
    w=w/w.mean()
    tr,te=train_test_split(np.arange(len(frame)),test_size=.2,random_state=42)
    m=RandomForestRegressor(n_estimators=200,max_depth=None,min_samples_split=2,
                            min_samples_leaf=1,max_features="sqrt",random_state=42,n_jobs=1,bootstrap=True)
    m.fit(X.iloc[tr], y[tr],sample_weight=w.iloc[tr])
    feats=X.rename(columns=ALIASES).columns.tolist()
    scores=m.feature_importances_
    ranking=[feats[i] for i in np.argsort(-scores)]
    location.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({"mean":X.mean(),"std":X.std()}).T.rename(columns=ALIASES).to_csv(location/"scaling.csv")
    processed.describe().to_csv(location/"preprocessed_data_statistics.csv")
    fi={'feature_names':feats,'importance_scores':scores.tolist(),'importance_ranking':ranking,
        'top_10_features':ranking,'top_10_scores':sorted(scores.tolist(),reverse=True),'feature_count':len(feats)}
    (location/'feature_importance.json').write_text(json.dumps(fi,indent=2))
    d={"score_by_feature":dict(zip(feats,scores.tolist())),"ranking":ranking,"n":len(frame),
       "train":len(tr),"test":len(te),"missing_targets":int(frame[TARGET].isna().sum()),
       "duplicate_rows_after_first":int(frame.duplicated().sum()),"methods":methods,"secondary_target_log":secondary_log}
    return d,processed,m.predict(X.iloc[te])

def clean_source(source, target):
    """Verify the eight repeats and each target match before selecting rows."""
    assert source.shape==(864,8) and len(target)==11
    for repetition in range(8):
        np.testing.assert_equal(source.iloc[508:523].to_numpy(),source.iloc[508+15*repetition:523+15*repetition].to_numpy())
    aliased=source.rename(columns=ALIASES).loc[:,target.columns]
    # A target measurement was supplied to two decimals for SSA, three for the uptake.
    atol=pd.Series(1e-8,index=target.columns)
    atol["SSA"]=.0050001; atol[TARGET]=.0005001
    matched_rows={}
    audit_target = target.copy()
    pore_columns = ["V", "Vmicro"]
    np.testing.assert_allclose(
        audit_target.loc["R0-9", pore_columns].to_numpy(dtype=float),
        [0.353, 0.342], rtol=0, atol=1e-8
    )
    for sample, row in audit_target.iterrows():
        aligned=aliased.sub(row).abs().le(atol,axis=1)
        matches=aligned.all(axis=1)
        assert matches.equals(aligned.drop(columns=TARGET).all(axis=1))
        positions=np.flatnonzero(matches)
        assert len(positions)==8 and np.all((positions>=508)&(positions<628))
        matched_rows[sample]=positions.tolist()
    clean=source.drop(source.index[508:628]).reset_index(drop=True)
    summary = {
        "zero_based_excluded_range": [508, 627],
        "excel_row_numbers_with_header_in_row_1": [510, 629],
        "match_indices_zero_based": matched_rows,
        "removed_count": len(source) - len(clean)
    }
    return clean, summary

def preprocess(train, test, source_stats):
    medians = train.median()
    tr = train.fillna(medians).astype(float).copy()
    te = test.fillna(medians).astype(float).copy()
    for key in train.columns:
        if abs(tr[key].skew()) > 0.5:
            minimum = tr[key].min()
            offset = 1.0 if minimum > 0 else abs(minimum) + 1.0
            tr[key] = np.log(tr[key] + offset)
            te[key] = np.log(te[key] + offset)
        if source_stats is None:
            center = tr[key].mean()
            scale = tr[key].std()
        else:
            center = source_stats["mean"][key]
            scale = source_stats["std"][key]
        if not np.isfinite(scale) or scale <= 0:
            center, scale = 0.0, 1.0
        tr[key] = (tr[key] - center) / scale
        te[key] = (te[key] - center) / scale
    return tr, te


def predict(X, y, rows_tr, rows_te, stats, params):
    tr, te = preprocess(X.iloc[rows_tr], X.iloc[rows_te], stats)
    model = XGBRegressor(**params)
    model.fit(tr, y.iloc[rows_tr].to_numpy(), verbose=False)
    return model.predict(te).astype(float)


def score(y, pred):
    return {
        "R2": float(r2_score(y, pred)),
        "EVS": float(explained_variance_score(y, pred)),
        "MAE_mmol_g": float(mean_absolute_error(y, pred)),
        "RMSE_mmol_g": float(np.sqrt(mean_squared_error(y, pred))),
        "MRE_percent": float(100 * np.mean(abs((y - pred) / y))),
    }


def run(data_dir, out):
    source = pd.read_excel(data_dir / "source.xlsx")
    target = pd.read_csv(data_dir / "S7_initial_11.csv").set_index("Sample")
    clean, audit = clean_source(source, target)
    clean.to_csv(out / "source_744.csv", index=False)
    info, _, _ = train_source(clean, out / "rf")
    audit["source_refit"] = info
    (out / "source_check.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    scaling = pd.read_csv(out / "rf" / "scaling.csv", index_col=0, float_precision="round_trip")
    stats = {"rank": info["ranking"], "mean": scaling.loc["mean"].to_dict(),
             "std": scaling.loc["std"].to_dict()}
    params = json.loads((data_dir / "xgb_params.json").read_text(encoding="utf-8"))
    y = target["AdsSTP"]
    df = target.drop(columns="AdsSTP")
    natural = list(df.columns)
    assert len(df) == 11 and df.index.is_unique and y.notna().all()
    assert natural == ["T", "v", "t", "r", "V", "Vmicro", "SSA"]
    rows = np.arange(len(y))
    arms = {"target_only": (natural, None),
            "clean_transfer": (stats["rank"], stats),
            "rf_order_target_scaling": (stats["rank"], None),
            "raw_order_rf_scaling": (natural, stats)}
    predictions = pd.DataFrame({"AdsSTP_mmol_g": y})
    metrics = {}
    for label, (order, stats) in arms.items():
        inputs = df[order]
        full = predict(inputs, y, rows, rows, stats, params)
        loo = np.full(len(rows), np.nan)
        for train, test in LeaveOneOut().split(inputs):
            loo[test] = predict(inputs, y, train, test, stats, params)
        assert np.isfinite(loo).all()
        predictions[label + "_fit"] = full
        predictions[label + "_loo"] = loo
        metrics[label] = {"feature_order": order, "train": score(y, full), "LOO": score(y, loo)}
    metadata = {"versions": {"xgboost": xgboost.__version__, "numpy": np.__version__,
                        "sklearn": sklearn.__version__, "pandas": pd.__version__},
           "xgb_params": params, "n_target": len(df), "methods": metrics}
    predictions.to_csv(out / "predictions.csv")
    (out / "metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    for label in ("target_only", "clean_transfer"):
        print(f"{label}: pooled leave-one-out R2 = {metrics[label]['LOO']['R2']:.6f}")

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="A new directory for results. By default, use my_run, my_run_2, and so on.")
    dest = parser.parse_args().output
    if dest is None:
        # Reserve a fresh directory even if two runs start at the same time.
        run_number = 1
        while True:
            name = "my_run" if run_number == 1 else f"my_run_{run_number}"
            dest = here / name
            try:
                dest.mkdir()
                break
            except FileExistsError:
                run_number += 1
    else:
        try:
            dest.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"{dest} already exists. Omit --output to choose a fresh directory automatically.")
    print(f"Results directory: {dest.resolve()}", flush=True)
    run(here / "data", dest)
