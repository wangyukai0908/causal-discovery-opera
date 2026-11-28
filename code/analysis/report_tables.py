"""Tables and figures used by the report (only from results/*.jsonl).
python analysis/report_tables.py
Writes tables/rep_*.tex and figures/fig_verify.pdf. Mean ± sample std (ddof=1)."""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load, agg, FIG, TAB, RES  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

E1_ORDER = ['PC', 'GES', 'BOSS', 'NOTEARS', 'GOLEM', 'DAGMA', 'DirectLiNGAM', 'SortnRegress', 'Part-DAGMA', 'OPERA']
V_ORDER = ['OPERA', 'OPERA-NV', 'OPERA-no-overlap', 'RefineOnly-EV-var', 'RefineOnly-EV-rand', 'RefineOnly-NV-rand',
           'BOSS', 'DAGMA', 'SortnRegress']
V_TEX = {'OPERA-no-overlap': 'OPERA (no overlap)', 'RefineOnly-EV-var': 'RefineOnly-EV (var order)',
         'RefineOnly-EV-rand': 'RefineOnly-EV (rand order)', 'RefineOnly-NV-rand': 'RefineOnly-NV (rand order)'}


def num(mu, sd, dg):
    if np.isnan(mu):
        return '--'
    s = f'{mu:.{dg}f}'
    if sd is not None and not np.isnan(sd):
        s += f'{{\\scriptsize$\\pm${sd:.{dg}f}}}'
    return s


def cell(x, m, dg, planned=None):
    """x: rows of one cell. Distinguishes timeout / skipped / failed."""
    if x is None or len(x) == 0:
        return '--'
    ok = x[x.status == 'ok']
    nto = int((x.status == 'timeout').sum())
    nsk = int((x.status == 'skipped_timeout').sum())
    ner = int((x.status == 'error').sum())
    if len(ok) == 0:
        if nto:
            return 'timeout'
        if ner:
            return 'failed'
        if nsk:
            return 'skipped'
        return '--'
    v = ok[m].astype(float)
    s = num(v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan, dg)
    b = planned or len(x)
    sup = []
    if len(ok) < b:
        sup.append(f'{len(ok)}/{b}')
    if nto:
        sup.append(f'{nto} timeout')
    if ner:
        sup.append(f'{ner} failed')
    if sup:
        s += r'$^{\text{' + ','.join(sup) + '}}$'
    return s


def write(name, lines):
    with open(os.path.join(TAB, name), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ---------------- E1: boundary table
def tab_scale():
    df = load('E1')
    lines = []
    for g in ['ER', 'SF']:
        lines.append(r'\midrule')
        lines.append(r'\multicolumn{10}{l}{\textit{' + g + r'2}} \\')
        for m in E1_ORDER:
            row = [m]
            for d in [100, 200, 500]:
                x = df[(df.graph == g) & (df.label == m) & (df.d == d)]
                pl = 3 if d >= 500 else 5
                row += [cell(x, 'shd_skel', 1, pl), cell(x, 'f1_skel', 2, pl), cell(x, 'runtime', 0, pl)]
            lines.append(' & '.join(row) + r' \\')
    write('rep_scale.tex', lines)


# ---------------- E_verify paired tables
def vload():
    p = os.path.join(RES, 'E_verify.jsonl')
    df = pd.DataFrame([json.loads(l) for l in open(p)])
    df['runtime'] = df['cpu_time'].where(df['cpu_time'].notna(), df['runtime']) if 'cpu_time' in df else df['runtime']
    return df


def tab_verify(d):
    df = vload()
    df = df[df.d == d]
    if df.empty:
        return False
    pl = 3
    L1, L2 = [], []
    for lab in V_ORDER:
        if lab not in set(df.label):
            continue
        r1, r2 = [V_TEX.get(lab, lab)], [V_TEX.get(lab, lab)]
        for g in ['ER', 'SF']:
            for st in [False, True]:
                x = df[(df.graph == g) & (df['std'] == st) & (df.label == lab)]
                r1 += [cell(x, 'shd_cpdag', 1, pl), cell(x, 'f1_skel', 3, pl)]
                r2 += [cell(x, 'shd_dir_strict', 1, pl), cell(x, 'runtime', 0, pl)]
        L1.append(' & '.join(r1) + r' \\')
        L2.append(' & '.join(r2) + r' \\')
        if lab in ('OPERA-no-overlap', 'RefineOnly-NV-rand'):
            L1.append(r'\midrule'); L2.append(r'\midrule')
    write(f'rep_verify{d}_cpdag.tex', L1)
    write(f'rep_verify{d}_dir.tex', L2)
    return True


def fig_verify(d=200):
    df = vload()
    df = df[(df.d == d) & (df.status == 'ok')]
    labs = [l for l in V_ORDER if l in set(df.label) or l in set(vload()[vload().d == d].label)]
    if not labs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, g in zip(axes, ['ER', 'SF']):
        x = np.arange(len(labs))
        for k, (st, col, name) in enumerate([(False, '#4C72B0', 'raw'), (True, '#DD8452', 'standardized')]):
            mu, sd, pos, heights, yerr = [], [], [], [], []
            for i, lab in enumerate(labs):
                v = df[(df.graph == g) & (df['std'] == st) & (df.label == lab)].shd_cpdag.astype(float)
                if len(v) == 0 or v.isna().all():
                    continue
                pos.append(x[i] + (k - 0.5) * 0.38)
                heights.append(float(v.mean()) + 1)
                yerr.append(float(v.std(ddof=1)) if len(v) > 1 else 0.0)
            if not pos:
                continue
            ax.bar(pos, heights, 0.38, yerr=yerr, color=col, label=name, capsize=1.5,
                   error_kw=dict(lw=0.6))
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels([V_TEX.get(l, l).replace(' (', '\n(') for l in labs], rotation=60,
                           ha='right', fontsize=6)
        ax.set_title(f'{g}2, d={d}')
    axes[0].set_ylabel('CPDAG-SHD + 1 (log)')
    axes[0].legend(frameon=False, loc='upper left', fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f'fig_verify{d}.pdf'))
    fig.savefig(os.path.join(FIG, f'fig_verify{d}.png'), dpi=200)
    plt.close(fig)


# ---------------- E7 ablation
ABL_TEX = {'OPERA': 'full OPERA', 'OPERA w/o skeleton': 'w/o skeleton', 'OPERA w/o overlap': 'w/o overlap',
           'OPERA w/o refine': 'w/o global refine', 'OPERA w/o order search': 'w/o order search (regress only)',
           'OPERA NV-score': 'NV score', 'OPERA init=var': 'init order = var', 'OPERA init=random': 'init order = random',
           'OPERA no tie-break': 'no variance tie-break', 'OPERA cs=20': 'chunk size 20', 'OPERA cs=80': 'chunk size 80',
           'OPERA cs=160': 'chunk size 160', 'OPERA single round': 'single refine round', 'OPERA final on A': 'final regress on skeleton',
           'OPERA local=BOSS': 'local learner = BOSS', 'OPERA w/o top-k corr': 'w/o marginal corr supplement'}


def tab_ablation():
    df = load('E7')
    lines = []
    for lab in ABL_TEX:
        row = [ABL_TEX[lab]]
        for g in ['ER', 'SF']:
            x = df[(df.graph == g) & (df.label == lab)]
            row += [cell(x, 'shd', 1, 3), cell(x, 'f1', 3, 3), cell(x, 'runtime', 0, 3)]
        lines.append(' & '.join(row) + r' \\')
    write('rep_ablation.tex', lines)


def varsort():
    df = vload()
    x = df[df.label == 'SortnRegress']
    out = {}
    for g in ['ER', 'SF']:
        for st in [False, True]:
            v = x[(x.graph == g) & (x['std'] == st)].varsortability.dropna()
            out[(g, st)] = (v.mean(), v.min(), v.max(), len(v))
    return out



E8_ORDER = ['PC', 'GES', 'BOSS', 'NOTEARS', 'GOLEM', 'DAGMA', 'DirectLiNGAM', 'SortnRegress', 'Part-DAGMA', 'OPERA', 'OPERA-NV']
E6_ORDER = ['PC', 'BOSS', 'DAGMA', 'NOTEARS', 'GOLEM', 'SortnRegress', 'OPERA', 'DAGMA-MLP']


def tab_e8():
    df = load('E8')
    if df.empty:
        return
    df = df.copy()
    df['net'] = df['real'].str.split(':').str[0]
    lines = []
    for lab in E8_ORDER:
        row = [lab]
        for net, pl in [('sachs', 1), ('ecoli70', 5), ('arth150', 5)]:
            x = df[(df.net == net) & (df.label == lab)]
            row += [cell(x, 'shd_cpdag', 1, pl), cell(x, 'f1_skel', 3, pl)]
        lines.append(' & '.join(row) + r' \\')
    write('rep_e8.tex', lines)


def tab_e6():
    df = load('E6')
    if df.empty:
        return
    lines = []
    for lab in E6_ORDER:
        row = [lab]
        for d in [10, 20, 50]:
            x = df[(df.d == d) & (df.label == lab)]
            row += [cell(x, 'shd_cpdag', 1, 3), cell(x, 'f1_skel', 3, 3), cell(x, 'runtime', 0, 3)]
        lines.append(' & '.join(row) + r' \\')
    write('rep_e6.tex', lines)


def tab_e1b():
    df = load('E1b')
    if df.empty:
        return
    lines = []
    for g in ['ER', 'SF']:
        lines.append(r'\midrule')
        lines.append(r'\multicolumn{4}{l}{\textit{' + g + r'2, $d=1000$, $n=1000$, budget 3600 CPU s}} \\')
        for lab in ['PC', 'BOSS', 'DAGMA', 'SortnRegress', 'OPERA']:
            x = df[(df.graph == g) & (df.label == lab)]
            row = [lab, cell(x, 'shd_cpdag', 1, 3), cell(x, 'f1_skel', 3, 3), cell(x, 'runtime', 0, 3)]
            lines.append(' & '.join(row) + r' \\')
    write('rep_e1b.tex', lines)


if __name__ == '__main__':
    tab_scale()
    for d in (200, 500):
        if tab_verify(d):
            print('verify', d, 'written')
            fig_verify(d)
    tab_ablation()
    tab_e8()
    tab_e6()
    tab_e1b()
    print(varsort())
