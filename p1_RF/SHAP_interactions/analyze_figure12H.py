"""Figure 12H replacement: mean absolute off-diagonal Tree SHAP interaction.
Run: python analyze_figure12H.py 'Main data(1).zip'
Or run with no arguments to select a zip. Does not retrain or randomly sample.
Only load your own trusted model pickle files.
"""
from pathlib import Path
import argparse, hashlib, io, json, os, sys, zipfile
import numpy as np
import pandas as pd
import joblib
import shap
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

RUN='20260208_025521'
ALIASES={'v':'speed','t':'time','r':'ratio'}
class Inputs:
    def __init__(self,path):
        self.path=Path(path)
        self.z=zipfile.ZipFile(path) if self.path.is_file() else None
        self.names=([i.filename for i in self.z.infolist() if not i.is_dir()] if self.z else
                    [str(p.relative_to(path)) for p in self.path.rglob('*') if p.is_file()])
        self.names=[n for n in self.names if '__MACOSX' not in n and not Path(n).name.startswith('.')]
    def find(self,basename):
        hits=[n for n in self.names if Path(n).name==basename and RUN in n]
        if len(hits)!=1:raise ValueError(f'Expected one {basename} for run {RUN}; found {len(hits)}: {hits}')
        return hits[0]
    def read(self,name):return self.z.read(name) if self.z else (self.path/name).read_bytes()
    def csv(self,name):return pd.read_csv(io.BytesIO(self.read(name)))

def save_csv(df,path):df.to_csv(path,index=False,encoding='utf-8-sig',float_format='%.17g')
def save_png(fig,path):
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=600,facecolor='white',bbox_inches='tight')
    raw=buf.getvalue()
    with Image.open(io.BytesIO(raw)) as im:im.load()
    path.write_bytes(raw);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',nargs='?',help='Main data folder or zip')
    parser.add_argument('--out',help='Output directory')
    args=parser.parse_args()
    if not args.input:
        import tkinter as tk
        from tkinter import filedialog
        win=tk.Tk();win.withdraw()
        args.input=filedialog.askopenfilename(title='Select Main data ZIP',filetypes=[('ZIP','*.zip')])
        win.destroy()
        if not args.input:return
    inp=Inputs(args.input)
    out=Path(args.out) if args.out else Path(args.input).resolve().parent/'Figure12H_SHAP_output'
    out.mkdir(parents=True,exist_ok=True)
    modelname=inp.find(f'RandomForest_{RUN}.pkl')
    weightname=inp.find(f'sample_weights_{RUN}.pkl')
    dataname=inp.find('preprocessed_data.csv')
    model=joblib.load(io.BytesIO(inp.read(modelname)));model.n_jobs=1
    weights=joblib.load(io.BytesIO(inp.read(weightname)))
    idx=np.asarray(weights['training_indices'],dtype=int)
    frame=inp.csv(dataname).rename(columns={v:k for k,v in ALIASES.items()})
    features=list(model.feature_names_in_)
    X=frame.iloc[idx][features].reset_index(drop=True)
    if not np.isfinite(X.to_numpy()).all():raise ValueError('Training features contain nonfinite values.')
    labels=[ALIASES.get(f,f) for f in features]
    print(f'Loaded saved RF and {len(X)} training rows; no retraining/resampling.',flush=True)
    explainer=shap.TreeExplainer(model,feature_perturbation='tree_path_dependent',model_output='raw')
    blocks=[]
    for start in range(0,len(X),64):
        b=np.asarray(explainer.shap_interaction_values(X.iloc[start:start+64]))
        if b.ndim!=3:raise ValueError(f'Expected single-output regression; got {b.shape}')
        blocks.append(b);print(f'SHAP interactions: {min(start+64,len(X))}/{len(X)}',flush=True)
    values=np.concatenate(blocks)
    expected=float(np.asarray(explainer.expected_value).reshape(-1)[0])
    add_error=float(np.max(np.abs(values.sum(axis=(1,2))+expected-model.predict(X))))
    symmetry_error=float(np.max(np.abs(values-values.transpose(0,2,1))))
    if add_error>1e-7 or symmetry_error>1e-7:raise ValueError('SHAP additivity/symmetry validation failed.')
    old=inp.csv(inp.find('shap_values.csv')).rename(columns={v:k for k,v in ALIASES.items()})
    if len(old)!=len(X):raise ValueError('Archived SHAP row count mismatch.')
    shap_error=float(np.max(np.abs(values.sum(axis=2)-old[features].to_numpy())))
    if shap_error>1e-7:raise ValueError('Interaction sums do not match archived Figure 11 SHAP values.')
    strength=np.abs(values).mean(axis=0)
    rows=[]
    for i in range(len(features)):
        for j in range(i+1,len(features)):
            rows.append({'Feature_1':labels[i],'Feature_2':labels[j],
                         'Pair':labels[i]+'–'+labels[j],
                         'Mean_abs_SHAP_interaction':float(strength[i,j]),
                         'Mean_signed_SHAP_interaction':float(values[:,i,j].mean()),
                         'N_samples':len(X)})
    result=pd.DataFrame(rows).sort_values('Mean_abs_SHAP_interaction',ascending=False).reset_index(drop=True)
    result.insert(0,'Rank',np.arange(1,len(result)+1))
    save_csv(result,out/'interaction_all_21_pairs.csv')
    save_csv(result.head(6),out/'interaction_top6.csv')
    pd.DataFrame(strength,index=labels,columns=labels).to_csv(out/'mean_absolute_interaction_matrix.csv',encoding='utf-8-sig')
    np.savez_compressed(out/'per_sample_SHAP_interactions.npz',interaction_values=values,training_indices=idx,feature_names=np.array(labels))
    sample=X.copy();sample.insert(0,'database_index_0based',idx);save_csv(sample,out/'used_training_samples_scaled.csv')
    # PDP descriptive statistics are separate from SHAP interaction strength.
    stats=[]
    for name in inp.names:
        if '/2D_Original_Scale/' in name and Path(name).name.startswith('2D_PDP_data_') and name.endswith('.json'):
            g=json.loads(inp.read(name));z=np.asarray(g['Z_values'],dtype=float)
            stats.append({'Pair':Path(name).stem.removeprefix('2D_PDP_data_'),
                          'PDP_mean':z.mean(),'PDP_min':z.min(),'PDP_max':z.max(),
                          'PDP_range':np.ptp(z),'Grid_points':z.size})
    if stats:save_csv(pd.DataFrame(stats),out/'PDP_surface_descriptive_statistics.csv')
    from render_figure12H import render
    render(out)
    meta={'run':RUN,'method':'Tree SHAP, tree_path_dependent, raw model output',
          'definition':'I_ij = mean_over_training_rows(abs(phi_ij)), i<j; single off-diagonal entry, not doubled',
          'aggregation':'unweighted arithmetic mean over all saved training rows',
          'target_scale':'transformed target scale; NOT mmol/g',
          'n_samples':len(X),'n_pairs':len(result),'no_retraining':True,'no_random_sampling':True,
          'max_additivity_error':add_error,'max_symmetry_error':symmetry_error,
          'max_difference_from_archived_SHAP':shap_error,
          'model_sha256':hashlib.sha256(inp.read(modelname)).hexdigest(),
          'training_indices_sha256':hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest(),
          'versions':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,
                      'sklearn':sklearn.__version__,'shap':shap.__version__},
          'caveat':'A new explicitly defined interaction analysis, not a recovery of unknown original Figure 12H. Absolute magnitude does not establish synergy, antagonism or causality.',
          'documentation':'https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html'}
    (out/'analysis_metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(result.head(6).to_string(index=False));print(f'Saved: {out}')
if __name__=='__main__':main()
