"""Paired verification table (E_verify): python analysis/verify_table.py [d]
Mean ± sample std (ddof=1) over seeds; status counts shown when not all runs finished."""
import json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
d = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rows = [json.loads(l) for l in open(os.path.join(ROOT, 'results', 'E_verify.jsonl'))]
df = pd.DataFrame(rows)
df = df[df.d == d]
ORDER = ['OPERA', 'OPERA-NV', 'OPERA-no-overlap', 'RefineOnly-EV-var', 'RefineOnly-EV-rand', 'RefineOnly-NV-rand',
         'BOSS', 'DAGMA', 'SortnRegress']
MET = [('shd_cpdag', 'CPDAG-SHD', 1), ('f1_skel', 'skel-F1', 3), ('shd_dir_strict', 'dir-SHD(strict)', 1),
       ('shd', 'SHD(fav)', 1), ('cpu_time', 'CPU s', 0)]


def ms(x, dg):
    x = x.dropna()
    if len(x) == 0:
        return '—'
    if len(x) == 1:
        return f'{x.iloc[0]:.{dg}f}'
    return f'{x.mean():.{dg}f}±{x.std(ddof=1):.{dg}f}'


out = []
for g in ['ER', 'SF']:
    for st in [False, True]:
        sub = df[(df.graph == g) & (df['std'] == st)]
        out.append(f'\n### {g}2, d={d}, {"standardised" if st else "raw"}\n')
        out.append('| method | ' + ' | '.join(m[1] for m in MET) + ' | runs |')
        out.append('|' + '---|' * (len(MET) + 2))
        for lab in ORDER:
            x = sub[sub.label == lab]
            if x.empty:
                continue
            ok = x[x.status == 'ok']
            runs = f"{len(ok)}/{len(x)}"
            nto = int((x.status == 'timeout').sum())
            if nto:
                runs += f' ({nto} timeout)'
            out.append(f'| {lab} | ' + ' | '.join(ms(ok[m], dg) if m in ok else '—' for m, _, dg in MET) + f' | {runs} |')
txt = '\n'.join(out)
print(txt)
open(os.path.join(ROOT, 'tables', f'verify_d{d}.md'), 'w').write(txt + '\n')
