"""D32 check: re-evaluated (host_data/results/D32/<run>/) vs original means, per cell.
Prints max |diff| per run and P3 rules (E040s2 flow). Does not modify anything."""
import glob, json, os
R = 'host_data/results'
for line in open('tools/d32_jobs.txt'):
    pass
runs = sorted({l.split()[0] for l in open('tools/d32_jobs.txt')})
for run in runs:
    diffs, miss, nser = [], 0, 0
    for l in open('tools/d32_jobs.txt'):
        r, s, ck, final = l.split()[:4]
        if r != run: continue
        o, n = f'{R}/{run}/{final}', f'{R}/D32/{run}/{final}'
        if not os.path.exists(n): miss += 1; continue
        eo, en = json.load(open(o))['eval'], json.load(open(n))['eval']
        for k, v in eo.items():
            if k in en:
                diffs.append(abs(en[k]['pdr'] - v['pdr'])); nser += en[k].get('pdr_series') is not None
    print(f"{run:22s} cells {len(diffs):3d} missing files {miss} with series {nser:3d} max|d| {max(diffs) if diffs else float('nan'):.3f}")
for s in range(3):
    f = f'{R}/D32/E040s2/flow/ac_local_seed{s}.json'
    if os.path.exists(f):
        e = json.load(open(f))['eval']
        print('P3 s%d' % s, {k: (round(v['pdr'], 2), {r: round(x['pdr'], 2) for r, x in v.get('rules', {}).items()}) for k, v in e.items()})
