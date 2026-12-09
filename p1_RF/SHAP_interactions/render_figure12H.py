"""Render the seven-column Figure 12H table from saved numeric results.
Run: python render_figure12H.py results
No retraining, resampling, or recomputation of SHAP values.
"""
from pathlib import Path
import argparse
import io
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

HEADERS = ['Feature1', 'Feature2', 'Interaction_Strength', 'Mean_Effect',
           'Min_Effect', 'Max_Effect', 'Effect_Range']

def render(out):
    out = Path(out)
    strengths = pd.read_csv(out / 'interaction_all_21_pairs.csv')
    stats = pd.read_csv(out / 'PDP_surface_descriptive_statistics.csv')
    lookup = {frozenset(r.Pair.split('_')): r for r in stats.itertuples()}
    if len(lookup) != 21:
        raise ValueError('Expected 21 unique PDP feature pairs.')
    # Keep the naming order used in the reference figure; joins are unordered.
    order = {f: i for i, f in enumerate(['V', 'SSA', 'Vmicro', 'ratio', 'speed', 'T', 'time'])}
    rows = []
    for r in strengths.sort_values('Mean_abs_SHAP_interaction', ascending=False).itertuples():
        a, b = sorted([r.Feature_1, r.Feature_2], key=order.get)
        s = lookup[frozenset([a, b])]
        rows.append([a, b, r.Mean_abs_SHAP_interaction,
                     s.PDP_mean, s.PDP_min, s.PDP_max, s.PDP_range])
    all_pairs = pd.DataFrame(rows, columns=HEADERS)
    if not np.isfinite(all_pairs.iloc[:, 2:].to_numpy()).all():
        raise ValueError('Nonfinite numeric results.')
    if not np.allclose(all_pairs.Max_Effect - all_pairs.Min_Effect, all_pairs.Effect_Range):
        raise ValueError('Effect range does not match max minus min.')
    all_pairs.to_csv(out / 'Figure12H_all21.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    top = all_pairs.head(6)
    top.to_csv(out / 'Figure12H_top6.csv', index=False, encoding='utf-8-sig', float_format='%.17g')
    fontdir = os.environ.get('RF_RESTORED_FONT_DIR')
    if fontdir:
        for p in Path(fontdir).glob('*'):
            if p.suffix.lower() in ('.ttf', '.otf'):
                font_manager.fontManager.addfont(str(p))
    if not any(f.name == 'Arial' for f in font_manager.fontManager.ttflist):
        raise RuntimeError('Install Arial to reproduce the reference font. Numeric tables are saved.')
    plt.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'axes.unicode_minus': False})
    fig = plt.figure(figsize=(10.95, 3.30), dpi=100, facecolor='white')
    ax = fig.add_axes([0.005, 0.015, 0.99, 0.97])
    ax.axis('off')
    cells = [[row[0], row[1], *[f'{v:.5f}' for v in row[2:]]]
             for row in top.itertuples(index=False, name=None)]
    tab = ax.table(cellText=cells, colLabels=HEADERS, cellLoc='center',
                   colWidths=[.085, .085, .23, .15, .15, .15, .15], bbox=[0, 0, 1, 1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(11)
    values = top.Interaction_Strength.to_numpy()
    norm = (values - values.min()) / (values.max() - values.min()) if np.ptp(values) else np.ones(6)
    for (row, col), cell in tab.get_celld().items():
        cell.set_edgecolor('#a8a8a8')
        cell.set_linewidth(.45)
        if row == 0:
            cell.set_facecolor('#fff0d8')
            cell.set_text_props(weight='bold')
        elif col < 2:
            cell.set_facecolor('#eeeeee')
        elif col == 2:
            cell.set_facecolor(plt.get_cmap('Oranges')(.15 + .4 * norm[row-1]))
            cell.set_text_props(weight='bold' if row <= 3 else 'normal')
        else:
            cell.set_facecolor('#ffffff' if row % 2 else '#f0f0f0')
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=600, facecolor='white')
    raw = buffer.getvalue()
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        assert im.size == (6570, 1980), im.size
    (out / 'Figure12H_original_format_600dpi.png').write_bytes(raw)
    fig.savefig(out / 'Figure12H_original_format.pdf', facecolor='white')
    plt.close(fig)
    print(top.to_string(index=False))
    return raw

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', default=str(Path(__file__).parent / 'results'))
    render(parser.parse_args().results)
