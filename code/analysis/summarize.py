"""Aggregate results/*.jsonl into tables (CSV + LaTeX) and figures.
python analysis/summarize.py"""
import json, os, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'figures')
TAB = os.path.join(ROOT, 'tables')
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'legend.fontsize': 7, 'figure.dpi': 150,
                     'font.sans-serif': ['Noto Sans CJK SC', 'DejaVu Sans'], 'axes.unicode_minus': False})
ORDER = ['PC', 'GES', 'BOSS', 'NOTEARS', 'GOLEM', 'DAGMA', 'DirectLiNGAM', 'SortnRegress', 'Part-DAGMA',
         'OPERA', 'OPERA-NV', 'OPERA-BOSS', 'DAGMA-MLP']
STYLE = {m: (c, mk) for m, c, mk in zip(ORDER, plt.cm.tab10.colors + plt.cm.Dark2.colors,
                                         ['o', 's', '^', 'v', '<', '>', 'D', 'x', '+', '*', 'P', 'h', 'X'])}


def _dedupe(df):
    """If a task was retried after an error, keep the later ok/timeout/skip row."""
    cols = ['label', 'graph', 'd', 'n', 'k', 'seed', 'std', 'noise', 'sem']
    if 'real' in df.columns:
        cols.append('real')
    cols = [c for c in cols if c in df.columns]
    if not cols or 'status' not in df:
        return df
    rank = {'ok': 3, 'timeout': 3, 'skipped_timeout': 3, 'error': 1}
    out = df.copy()
    out['_i'] = range(len(out))
    out['_r'] = out['status'].map(lambda s: rank.get(s, 0))
    out = out.sort_values(['_r', '_i']).drop_duplicates(subset=cols, keep='last')
    return out.drop(columns=['_i', '_r'])


def load(exp):
    p = os.path.join(RES, f'{exp}.jsonl')
    if not os.path.exists(p):
        return pd.DataFrame()
    rows = [json.loads(l) for l in open(p)]
    df = pd.DataFrame(rows)
    if 'label' not in df:
        df['label'] = df['method']
    df = _dedupe(df)
    # Runs that finished but used more CPU than the budget (from before the CPU watchdog
    # was in place) are counted as timeouts: under the stated budget they would not finish.
    if 'cpu_time' in df:
        tb = df['timeout'].astype(float) if 'timeout' in df else 1800.0
        over = (df['status'] == 'ok') & (df['cpu_time'].astype(float) > tb)
        df['over_budget'] = over
        df.loc[over, 'status'] = 'timeout'
    if 'shd' in df and 'reversed' in df:
        sk = df['shd'] - df['reversed']
        df['shd_skel'] = df['shd_skel'].where(df['shd_skel'].notna(), sk) if 'shd_skel' in df else sk
    df['ok'] = df['status'] == 'ok'
    if exp == 'E1' and 'seed' in df:
        # the grid uses seeds 0-2 at d>=500 for every method; extra OPERA seeds (3, 4)
        # that were run earlier are reported only in the text, not in the paired tables
        df = df[~((df['d'] >= 500) & (df['seed'] >= 3))].copy()
    df['wall_time'] = df['runtime']
    # Prefer CPU time: a paused host inflates wall-clock time (we have seen 5-20x).
    # If CPU time is missing and wall time is longer than the budget, drop it from
    # the time average rather than plotting a host-pause artefact.
    runtime = df['runtime'].astype(float)
    if 'cpu_time' in df:
        cpu = df['cpu_time'].astype(float)
        inflated = cpu.notna() & (runtime > 2.5 * cpu + 30)
        runtime = runtime.where(~inflated, cpu)
        runtime = cpu.where(cpu.notna(), runtime)
    budget = df['timeout'].astype(float) if 'timeout' in df else 1800
    no_cpu = (~df['cpu_time'].notna()) if 'cpu_time' in df else True
    runtime = runtime.where(~(no_cpu & (runtime > budget * 1.2)), other=float('nan'))
    df['runtime'] = runtime
    return df


def agg(df, by, metrics=('shd', 'nshd', 'f1', 'tpr', 'fdr', 'runtime', 'mem_mb', 'shd_cpdag', 'shd_skel',
                         'shd_dir_strict', 'f1_cpdag', 'f1_skel')):
    """Mean and sample std (ddof=1) over seeds of successful runs, plus counts:
    n_ok (status ok), n_to (status timeout: ran and hit the CPU budget),
    n_skip (status skipped_timeout: not run because a smaller d of the same
    method/setting already timed out), n_all (all rows)."""
    g = df.groupby(by)
    st = lambda x, v: int((x['status'] == v).sum())
    out = g.apply(lambda x: pd.Series({**{f'{m}_mean': x.loc[x.ok, m].mean() if m in x else np.nan for m in metrics},
                                       **{f'{m}_std': x.loc[x.ok, m].std(ddof=1) if m in x else np.nan for m in metrics},
                                       'n_ok': int(x.ok.sum()), 'n_to': st(x, 'timeout'),
                                       'n_skip': st(x, 'skipped_timeout'),
                                       'n_err': st(x, 'error'), 'n_all': len(x)}), include_groups=False)
    return out.reset_index()


def fmt(m, s, n_ok, n, digits=1, n_to=None, n_err=None):
    if n_ok == 0:
        if n_to is None or n_to > 0:
            return 'TO'
        if n_err:
            return 'ERR'
        return 'NR'
    t = f'{m:.{digits}f}' + (f'$\\pm${s:.{digits}f}' if not np.isnan(s) else '')
    if n_ok < n:
        t += f'$^{{{n_ok}/{n}}}$'
    return t


def scale_figure():
    df = load('E1')
    if df.empty:
        return
    a = agg(df, ['graph', 'd', 'label'])
    a.to_csv(os.path.join(TAB, 'E1_summary.csv'), index=False)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2))
    for r, g in enumerate(['ER', 'SF']):
        for c, (met, yl) in enumerate([('nshd', 'normalized SHD'), ('f1_skel', 'skeleton F1'), ('runtime', 'CPU time (s)')]):
            ax = axes[r, c]
            for m in ORDER:
                sub = a[(a.graph == g) & (a.label == m) & (a.n_ok > 0)].sort_values('d')
                if sub.empty:
                    continue
                col, mk = STYLE[m]
                ax.errorbar(sub.d, sub[f'{met}_mean'], yerr=sub[f'{met}_std'], label=m, color=col, marker=mk,
                            ms=3, lw=1.2 if m.startswith('OPERA') else 0.8, capsize=1.5)
            ax.set_xscale('log')
            if met == 'runtime':
                ax.set_yscale('log')
                ax.axhline(1800, color='gray', ls=':', lw=0.8)
            ax.set_xticks([10, 20, 50, 100, 200, 500])
            ax.set_xticklabels([10, 20, 50, 100, 200, 500])
            ax.set_title(f'{g}2: {yl}')
            ax.set_xlabel('number of variables d')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, 'fig_scale.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_scale.png'), dpi=200)
    plt.close(fig)
    # LaTeX table d in {100,200,500}
    lines = []
    for g in ['ER', 'SF']:
        for m in ORDER:
            row = [m if g == 'ER' else m]
            any_ = False
            for d in [50, 100, 200, 500]:
                s = a[(a.graph == g) & (a.label == m) & (a.d == d)]
                if s.empty:
                    row += ['--', '--']
                    continue
                any_ = True
                s = s.iloc[0]
                row += [fmt(s.shd_mean, s.shd_std, s.n_ok, s.n_all, n_to=s.n_to), fmt(s.runtime_mean, s.runtime_std, s.n_ok, s.n_all, 0, n_to=s.n_to)]
            if any_:
                lines.append((g, ' & '.join(row) + r' \\'))
    with open(os.path.join(TAB, 'E1_table.tex'), 'w') as f:
        for g in ['ER', 'SF']:
            f.write(r'\midrule' + '\n' + r'\multicolumn{9}{l}{\textit{' + g + r'2 graph}} \\' + '\n')
            for gg, l in lines:
                if gg == g:
                    f.write(l + '\n')


def simple_line(exp, xcol, xlabel, fname, metric='nshd', ylabel='normalized SHD', groupby_extra=None, logx=True):
    df = load(exp)
    if df.empty:
        return None
    if exp in ('E2', 'E3'):  # borrow the shared setting from E1 (identical data and seeds)
        e1 = load('E1')
        e1 = e1[(e1.graph == 'ER') & (e1.d == 100) & (e1.seed < 3)]
        df = pd.concat([df, e1], ignore_index=True)
    a = agg(df, [xcol, 'label'])
    a.to_csv(os.path.join(TAB, f'{exp}_summary.csv'), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for ax, (met, yl) in zip(axes, [(metric, ylabel), ('runtime', 'runtime (s)')]):
        for m in ORDER:
            sub = a[(a.label == m) & (a.n_ok > 0)].sort_values(xcol)
            if sub.empty:
                continue
            col, mk = STYLE[m]
            ax.errorbar(sub[xcol], sub[f'{met}_mean'], yerr=sub[f'{met}_std'], label=m, color=col, marker=mk, ms=3,
                        lw=1.2 if m.startswith('OPERA') else 0.8, capsize=1.5)
        if logx:
            ax.set_xscale('log')
        if met == 'runtime':
            ax.set_yscale('log')
        ax.set_xlabel(xlabel)
        ax.set_title(yl)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='center right', frameon=False)
    fig.tight_layout(rect=(0, 0, 0.83, 1))
    fig.savefig(os.path.join(FIG, fname + '.pdf'))
    fig.savefig(os.path.join(FIG, fname + '.png'), dpi=200)
    plt.close(fig)
    return a


def table_generic(exp, keys, fname, metrics=('shd', 'f1', 'runtime')):
    df = load(exp)
    if df.empty:
        return None
    if exp == 'E4':
        e1 = load('E1')
        e1 = e1[(e1.graph == 'ER') & (e1.d == 50) & (e1.seed < 3)]
        df = pd.concat([df, e1], ignore_index=True)
    a = agg(df, keys + ['label'])
    a.to_csv(os.path.join(TAB, f'{fname}.csv'), index=False)
    return a


def std_figure():
    df = load('E5')
    e1 = load('E1')
    if df.empty:
        return
    e1 = e1[e1.d.isin([20, 50, 100, 200]) & (e1.seed < 3)]
    both = pd.concat([df, e1], ignore_index=True)
    a = agg(both, ['graph', 'd', 'std', 'label'])
    a.to_csv(os.path.join(TAB, 'E5_summary.csv'), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ms = [m for m in ORDER if m in set(a.label)]
    for ax, g in zip(axes, ['ER', 'SF']):
        x = np.arange(len(ms))
        for k, (st, hatch) in enumerate([(False, ''), (True, '//')]):
            vals = [a[(a.graph == g) & (a.d == 100) & (a['std'] == st) & (a.label == m)].f1_mean.mean() for m in ms]
            ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label='raw' if not st else 'standardized', hatch=hatch,
                   color='#4C72B0' if not st else '#DD8452')
        ax.set_xticks(x)
        ax.set_xticklabels(ms, rotation=60, ha='right')
        ax.set_ylabel('F1')
        ax.set_title(f'{g}2, d=100')
        ax.set_ylim(0, 1.05)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'fig_std.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_std.png'), dpi=200)
    plt.close(fig)


def ablation():
    df = load('E7')
    if df.empty:
        return
    a = agg(df, ['graph', 'label'])
    a.to_csv(os.path.join(TAB, 'E7_summary.csv'), index=False)


def real():
    df = load('E8')
    if df.empty:
        return
    df['net'] = df['real'].str.split(':').str[0]
    a = agg(df, ['net', 'label'])
    a.to_csv(os.path.join(TAB, 'E8_summary.csv'), index=False)



def sample_curves():
    """Fixed-n (E3, d=100) and fixed n/d=5 (E3b) curves in one figure."""
    e3 = load('E3')
    e3b = load('E3b')
    if e3.empty and e3b.empty:
        return
    if not e3.empty:
        e1 = load('E1')
        e1 = e1[(e1.graph == 'ER') & (e1.d == 100) & (e1.seed < 3)]
        e3 = pd.concat([e3, e1], ignore_index=True)
        a3 = agg(e3, ['n', 'label'])
        a3.to_csv(os.path.join(TAB, 'E3_summary.csv'), index=False)
    if not e3b.empty:
        a3b = agg(e3b, ['d', 'label'])
        a3b.to_csv(os.path.join(TAB, 'E3b_summary.csv'), index=False)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
    panels = []
    if not e3.empty:
        panels.append((axes[0, 0], a3, 'n', 'sample size n (d=100 fixed)', 'nshd', 'normalized SHD', True, 'E3: fixed n'))
        panels.append((axes[0, 1], a3, 'n', 'sample size n (d=100 fixed)', 'runtime', 'CPU time (s)', True, 'E3: runtime'))
    if not e3b.empty:
        panels.append((axes[1, 0], a3b, 'd', 'variables d (n=5d)', 'nshd', 'normalized SHD', False, 'E3b: fixed n/d=5'))
        panels.append((axes[1, 1], a3b, 'd', 'variables d (n=5d)', 'runtime', 'CPU time (s)', False, 'E3b: runtime'))
    for ax, a, xcol, xlabel, met, yl, logx, title in panels:
        for m in ORDER:
            sub = a[(a.label == m) & (a.n_ok > 0)].sort_values(xcol)
            if sub.empty:
                continue
            col, mk = STYLE[m]
            ax.errorbar(sub[xcol], sub[f'{met}_mean'], yerr=sub[f'{met}_std'], label=m, color=col, marker=mk,
                        ms=3, lw=1.2 if m.startswith('OPERA') else 0.8, capsize=1.5)
        if logx:
            ax.set_xscale('log')
        if met == 'runtime':
            ax.set_yscale('log')
            ax.axhline(900, color='gray', ls=':', lw=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(yl)
        ax.set_title(title)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, 'fig_samples.pdf'))
    fig.savefig(os.path.join(FIG, 'fig_samples.png'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    scale_figure()
    if os.path.exists(os.path.join(RES, 'E2.jsonl')):
        simple_line('E2', 'k', 'expected degree k (ER-k)', 'fig_density', logx=False)
    sample_curves()
    table_generic('E4', ['noise'], 'E4_summary')
    std_figure()
    ablation()
    real()
    for e in ['E6', 'E1b']:
        df = load(e)
        if not df.empty:
            agg(df, ['graph', 'd', 'label'] if e == 'E1b' else ['d', 'label']).to_csv(os.path.join(TAB, f'{e}_summary.csv'), index=False)
    print('done')
