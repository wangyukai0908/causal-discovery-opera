"""Turn tables/*_summary.csv into LaTeX fragments used by the report (tables/*.tex)."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
TAB = os.path.join(ROOT, 'tables')
ORDER = ['PC', 'GES', 'BOSS', 'NOTEARS', 'GOLEM', 'DAGMA', 'DirectLiNGAM', 'SortnRegress', 'Part-DAGMA',
         'DAGMA-MLP', 'OPERA', 'OPERA-NV']


def rd(name):
    p = os.path.join(TAB, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def cell(r, m, digits=1, best=None):
    # timeout = ran and hit the CPU budget; skipped = not run because a smaller d of the
    # same method/setting had already timed out (chain rule); -- = not in the grid
    if r is None:
        return '--'
    if r['n_ok'] == 0:
        return 'timeout' if r.get('n_to', 1) > 0 else 'skipped'
    mu, sd = r[f'{m}_mean'], r[f'{m}_std']
    s = f'{mu:.{digits}f}' + (f'{{\\scriptsize$\\pm${sd:.{digits}f}}}' if not np.isnan(sd) else '')
    if best is not None and abs(mu - best) < 1e-9:
        s = r'\textbf{' + s + '}'
    if r['n_ok'] < r['n_all']:
        s += f'$^{{{int(r["n_ok"])}/{int(r["n_all"])}}}$'
    return s


def get(df, **kw):
    sub = df
    for k, v in kw.items():
        sub = sub[sub[k] == v]
    return None if sub.empty else sub.iloc[0]


def write(name, text):
    with open(os.path.join(TAB, name), 'w') as f:
        f.write(text)


def best_of(df, metric, lower=True, **kw):
    sub = df
    for k, v in kw.items():
        sub = sub[sub[k] == v]
    sub = sub[sub.n_ok == sub.n_all]
    if sub.empty:
        return None
    return sub[f'{metric}_mean'].min() if lower else sub[f'{metric}_mean'].max()


def t_scale():
    a = rd('E1_summary.csv')
    if a is None:
        return
    ds = [100, 200, 500]
    lines = []
    for g in ['ER', 'SF']:
        lines.append(r'\midrule' + f'\n\\multicolumn{{{1 + 3 * len(ds)}}}{{l}}{{\\textit{{{g}2}}}} \\\\')
        for m in ORDER:
            if a[(a.graph == g) & (a.label == m)].empty:
                continue
            row = [m]
            for d in ds:
                r = get(a, graph=g, d=d, label=m)
                row += [cell(r, 'shd', 1, best_of(a, 'shd', graph=g, d=d)),
                        cell(r, 'f1', 2, best_of(a, 'f1', False, graph=g, d=d)),
                        cell(r, 'runtime', 0)]
            lines.append(' & '.join(row) + r' \\')
    write('tab_scale.tex', '\n'.join(lines) + '\n')


def t_simple(csv, key, values, metric, out, digits=2, lower=False, labels=None, extra_filter=None):
    a = rd(csv)
    if a is None:
        return
    if extra_filter:
        for k, v in extra_filter.items():
            a = a[a[k] == v]
    lines = []
    for m in ORDER:
        if a[a.label == m].empty:
            continue
        row = [m]
        for v in values:
            r = get(a, **{key: v, 'label': m})
            row.append(cell(r, metric, digits, best_of(a, metric, lower, **{key: v})))
        lines.append(' & '.join(row) + r' \\')
    write(out, '\n'.join(lines) + '\n')


def t_std():
    a = rd('E5_summary.csv')
    if a is None:
        return
    lines = []
    for m in ORDER:
        if a[a.label == m].empty:
            continue
        row = [m]
        for g in ['ER', 'SF']:
            for st in [False, True]:
                r = get(a, graph=g, d=100, std=st, label=m)
                row.append(cell(r, 'f1', 2, best_of(a, 'f1', False, graph=g, d=100, std=st)))
            r = get(a, graph=g, d=200, std=True, label=m)
            row.append(cell(r, 'f1', 2, best_of(a, 'f1', False, graph=g, d=200, std=True)))
        lines.append(' & '.join(row) + r' \\')
    write('tab_std.tex', '\n'.join(lines) + '\n')


def t_ablation():
    a = rd('E7_summary.csv')
    if a is None:
        return
    labs = list(dict.fromkeys(a.label))
    lines = []
    for lab in labs:
        row = [lab.replace('OPERA ', '').replace('OPERA', 'full OPERA')]
        for g in ['ER', 'SF']:
            r = get(a, graph=g, label=lab)
            row += [cell(r, 'shd', 1), cell(r, 'f1', 3), cell(r, 'runtime', 0)]
        lines.append(' & '.join(row) + r' \\')
    write('tab_ablation.tex', '\n'.join(lines) + '\n')


def t_real():
    a = rd('E8_summary.csv')
    if a is None:
        return
    lines = []
    for m in ORDER:
        if a[a.label == m].empty:
            continue
        row = [m]
        for net in ['sachs', 'ecoli70', 'arth150']:
            r = get(a, net=net, label=m)
            row += [cell(r, 'shd', 1, best_of(a, 'shd', net=net)), cell(r, 'f1', 2, best_of(a, 'f1', False, net=net))]
        lines.append(' & '.join(row) + r' \\')
    write('tab_real.tex', '\n'.join(lines) + '\n')


def t_big():
    a = rd('E1b_summary.csv')
    if a is None:
        return
    lines = []
    for m in ['PC', 'BOSS', 'DAGMA', 'SortnRegress', 'OPERA']:
        row = [m]
        for g in ['ER', 'SF']:
            r = get(a, graph=g, label=m)
            row += [cell(r, 'shd', 1), cell(r, 'f1', 3), cell(r, 'runtime', 0)]
        lines.append(' & '.join(row) + r' \\')
    write('tab_big.tex', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    t_scale()
    t_simple('E4_summary.csv', 'noise', ['gauss', 'exp', 'gumbel', 'uniform'], 'f1', 'tab_noise.tex')
    t_simple('E6_summary.csv', 'd', [10, 20, 50], 'f1', 'tab_nonlinear.tex')
    t_std()
    t_ablation()
    t_real()
    t_big()
    print('tables written')
