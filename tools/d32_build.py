"""Build host_data/results/D32ci/: the D32 re-evaluation with per-episode pdr_series, every cell equal to
the original. Source: D32/ for all cells, except base fail0/fail2 of the failure-trained runs, which come
from D32proof/ (evaluated after a restore_intact(), i.e. in the link order the originals had; see runs.md).
Originals, D32/ and D32proof/ are read only. Fails, writing nothing, if any cell does not match."""
import json, os, sys
R = 'host_data/results'
PROOF = {'idqn_p4_rhf', 'idqn_p4_fail', 'ac_local_rhf', 'ac_central_rhf', 'ac_local_duel_rhf', 'ac_central_duel_rhf'}
out, errs, n, swapped = {}, [], 0, 0
load = lambda p: json.load(open(p))
for l in open('tools/d32_jobs.txt'):
    run, s, _, final = l.split()[:4]
    tag = l.split('--eval-tag ')[1].split()[0]
    o, d = load(f'{R}/{run}/{final}'), load(f'{R}/D32/{run}/{final}')
    src = {k: 'D32' for k in d['eval']}
    if run in PROOF and tag == 'base':
        p = load(f"{R}/D32proof/{run}/{final.replace('.json', '_proof.json')}")
        for k in ('fail0', 'fail2'):
            d['eval'][k] = p['eval'][k]; src[k] = 'D32proof'; swapped += 1
    if set(d['eval']) != set(o['eval']): errs.append((run, final, 'cell sets differ'))
    for k, v in o['eval'].items():
        c = d['eval'].get(k, {}); ser = c.get('pdr_series') or []; n += 1
        for q, x in v.items():
            if isinstance(x, (int, float)) and abs(c.get(q, 1e9) - x) > 1e-9: errs.append((run, final, k, q, x, c.get(q)))
        if len(ser) != 20 or abs(sum(ser) / 20 - c['pdr']) > 1e-6: errs.append((run, final, k, 'series', len(ser)))
    d['cell_source'] = src
    out[f'{R}/D32ci/{run}/{final}'] = d
print(f'{len(out)} files, {n} cells, {swapped} from D32proof, {len(errs)} mismatches')
if errs: print(*errs[:20], sep='\n'); sys.exit(1)
for f, d in out.items():
    os.makedirs(os.path.dirname(f), exist_ok=True); json.dump(d, open(f, 'w'))
