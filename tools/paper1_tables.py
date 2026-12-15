#!/usr/bin/env python3
"""Regenerate every table and figure of Paper 1 (credit-assignment version) from results.

Reads only result files under host_data/results (copied from the server with
rsync, JSON only) and writes:

  paper/paper1_v2/tables/T*.tex   LaTeX table bodies, \\input by paper1_v2.tex
  paper/paper1_v2/figures/F*.pdf  figures (needs matplotlib; skipped without it)
  paper/paper1_v2/numbers.json    every number quoted in the text, for checking

All policies and rules at a given load and failure count were evaluated on the
same traffic (StandaloneExperimentRunner._attack_episodes reseeds the traffic
with seed 20240601), so differences are paired. Learned rows are means over the
three training seeds; the per-seed values are kept in numbers.json.

    .venv-plots/bin/python tools/paper1_tables.py
"""
import glob
import json
import os
import statistics as st
import sys

R = os.path.join(os.path.dirname(__file__), '..', 'host_data', 'results')
OUT = os.path.join(os.path.dirname(__file__), '..', 'paper', 'paper1_v2')
NUM = {}


def load(path):
    with open(os.path.join(R, path)) as f:
        return json.load(f)


def ceiling(run, n, sub='eval'):
    """{rule or 'policy': PDR} of a run_eval.sh damage-ceiling file."""
    p = os.path.join(R, run, sub, f'n_{n}', 'damage_ceiling.json')
    if not os.path.exists(p):
        return {}
    d = load(os.path.relpath(p, R))
    return {k: v['mean_end_to_end_pdr'] for k, v in d.items() if k != '_meta'}


def seeds(run, tag='', key='fail0', field='pdr'):
    """Per-seed values of an idqn_control result ({prefix}_seed<s>{tag}.json)."""
    vals = []
    for f in sorted(glob.glob(os.path.join(R, run, f'*_seed?{tag}.json'))):
        e = json.load(open(f))['eval'].get(key)
        if e and field in e:
            vals.append(e[field])
    return vals


def mean(v):
    return st.mean(v) if v else None


def fmt(x, nd=1, pct=False):
    if x is None:
        return '--'
    return f'{100 * x:.{nd}f}' if pct else f'{x:.{nd}f}'


def write_table(name, header, rows, note=None):
    os.makedirs(os.path.join(OUT, 'tables'), exist_ok=True)
    lines = [r'\toprule', ' & '.join(header) + r' \\', r'\midrule']
    for r in rows:
        lines.append(r'\midrule' if r == 'MID' else ' & '.join(r) + r' \\')
    lines.append(r'\bottomrule')
    if note:
        lines.append('% ' + note)
    with open(os.path.join(OUT, 'tables', f'{name}.tex'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ── T1: the v1 policies (step reward, sigmoid actor, joint critic) ───────────────
attr = load('policy_attribution.json')
tel = load('telemetry_reliance_summary.json')
rows = []
for v in ['CC-Simple', 'CC-Duelling', 'LC-Simple', 'LC-Duelling',
          'CC-Simple-GNN', 'CC-Duelling-GNN', 'LC-Duelling-GNN']:
    a = attr[v]['fail0']
    pdr = load(f'ceil2x/{v}/damage_ceiling.json')['policy']['mean_end_to_end_pdr']
    drop = tel[v]['ablate_shuffle']['drop_pp']   # PDR lost when path telemetry is shuffled (pp)
    NUM[f'v1/{v}'] = dict(pdr=pdr, static=a['static_share_live'], ll=a['greedy_agreement'],
                          chance=a['greedy_chance'], sat=a['saturation_live'], shuffle_drop=drop)
    rows.append([v, fmt(pdr), fmt(a['static_share_live'], 0, True), fmt(a['greedy_agreement'], 0, True),
                 fmt(a['greedy_chance'], 0, True), fmt(a['saturation_live'], 0, True), f'{drop:.2f}'])
rules2x = {k: v['mean_end_to_end_pdr'] for k, v in load('ceil2x/CC-Simple/damage_ceiling.json').items()
           if k != '_meta'}
NUM['rules_2x_k1_packet'] = rules2x
rows += ['MID'] + [[n, fmt(rules2x[k]), '--', '--', '--', '--', '--']
                   for n, k in [('Greedy', 'greedy'), ('Random (per packet)', 'random'),
                                ('Shortest path', 'sp'), ('Worst path', 'worst')]]
write_table('T1_v1', ['Policy', 'PDR', 'Static', 'Least-loaded', 'Chance', 'Saturated', 'Shuffle loss'], rows)

# ── T2: baseline realism (2x, original traffic granularity) ──────────────────────
re0 = {**ceiling('v2_pilot_lc', 0, 'eval_realism'), **ceiling('v2_pilot_lc', 0, 'eval_realism2')}
re4 = {**ceiling('v2_pilot_lc', 4, 'eval_realism'), **ceiling('v2_pilot_lc', 4, 'eval_realism2')}
NUM['realism_2x'] = {'n0': re0, 'n4': re4}
spec = [('Random', 'per packet', 'random'), ('Random (ECMP)', 'per flow', 'random+flow'),
        ('Greedy', 'per packet', 'greedy'), ('Greedy', 'per flow', 'greedy+flow'),
        ('Greedy, 1 step old', 'per packet', 'greedy_stale1'),
        ('Greedy, 2 steps old', 'per packet', 'greedy_stale2'),
        ('Greedy, 4 steps old', 'per packet', 'greedy_stale4'),
        ('Greedy, 8 steps old', 'per packet', 'greedy_stale8'),
        ('Greedy, 2 steps old', 'per flow', 'greedy_stale2+flow'),
        ('Greedy, 4 steps old', 'per flow', 'greedy_stale4+flow')]
write_table('T2_realism', ['Rule', 'Path choice', '$n=0$', '$n=4$'],
            [[a, b, fmt(re0.get(k)), fmt(re4.get(k))] for a, b, k in spec])

# ── T3: traffic granularity sweep (pinned flows) ─────────────────────────────────
gran = []
for f in sorted(glob.glob(os.path.join(R, 'granularity', 'k*.log'))):
    gran += [json.loads(l) for l in open(f) if l.startswith('{')]
gran.sort(key=lambda r: (r['load'], r['k']))
NUM['granularity'] = gran
rows = []
for g in gran:
    rows.append([f"{g['load']:g}$\\times$", str(g['k']), f"{g['flows_per_step']:.1f}",
                 f"{g['active_decisions_pct']:.1f}", fmt(g['sp']), fmt(g['random']), fmt(g['greedy']),
                 fmt(g['greedy_stale2']), fmt(g['greedy_stale4']), fmt(g['worst'])])
write_table('T3_granularity', ['Load', '$k$', 'Flows/step', 'Live (\\%)', 'SP', 'ECMP', 'Greedy',
                               'Greedy$_{2}$', 'Greedy$_{4}$', 'Worst'], rows)

# ── T4: step-reward attempts (pilots) ────────────────────────────────────────────
def attribution(run, var):
    p = os.path.join(R, run, 'eval', f'{var}_attribution.json')
    if not os.path.exists(p):
        return None, None
    a = json.load(open(p))[var]['fail0']
    return a['greedy_agreement'], a['greedy_chance']


pil = [('v1 local critic (sigmoid, joint critic)', None, 'LC-Simple'),
       ('Softmax actor + factored critic, LC', 'v2_pilot_lc', 'LC-Simple'),
       ('Softmax actor + factored critic, CC', 'v2_pilot_cc', 'CC-Simple'),
       ('+ entropy 0.01, LC', 'v2_p2_lc_e01', 'LC-Simple'),
       ('+ entropy 0.05, LC', 'v2_p2_lc_e05', 'LC-Simple'),
       ('+ observation critic, CC', 'v2_p2_cc', 'CC-Simple'),
       ('+ per-agent credit $w{=}0.5$, LC', 'v2_p3_lc_w05', 'LC-Simple'),
       ('+ per-agent credit $w{=}1$, LC', 'v2_p3_lc_w10', 'LC-Simple'),
       ('+ per-agent credit $w{=}0.5$, CC', 'v2_p3_cc', 'CC-Simple')]
rows = []
for name, run, var in pil:
    if run is None:
        p0 = load('ceil2x/LC-Simple/damage_ceiling.json')['policy']['mean_end_to_end_pdr']
        p8 = None
        ll, ch = NUM['v1/LC-Simple']['ll'], NUM['v1/LC-Simple']['chance']
    else:
        p0, p8 = ceiling(run, 0).get('policy'), ceiling(run, 8).get('policy')
        ll, ch = attribution(run, var)
    NUM[f'pilot/{run or "v1"}'] = dict(pdr0=p0, pdr8=p8, ll=ll, chance=ch)
    rows.append([name, fmt(p0), fmt(p8), fmt(ll, 0, True), fmt(ch, 0, True)])
r0, r8 = ceiling('v2_pilot_lc', 0), ceiling('v2_pilot_lc', 8)
rows += ['MID', ['Random (per packet)', fmt(r0['random']), fmt(r8['random']), '--', '--'],
         ['Greedy', fmt(r0['greedy']), fmt(r8['greedy']), '--', '--']]
write_table('T4_pilots', ['Configuration', '$n=0$', '$n=8$', 'Least-loaded', 'Chance'], rows)

# ── realistic regime (3x, pinned, k=4): rules ────────────────────────────────────
NS = [0, 2, 4, 6, 8]
rules3 = {n: ceiling('v2_p4_lc', n, 'eval_3x') for n in NS}
NUM['rules_3x'] = rules3
fc = load('v2_p4_lc/flow_choice_3x.json')
NUM['flow_choice_3x'] = fc


def learner(run, tag=''):
    out = {}
    for n in NS:
        v = seeds(run, tag, f'fail{n}')
        if v:
            out[n] = v
    for k in ('fail0_stale2', 'fail4_stale2'):
        v = seeds(run, tag, k)
        if v:
            out[k] = v
    ll = seeds(run, tag, 'fail0', 'least_loaded')
    ch = seeds(run, tag, 'fail0', 'chance')
    out['ll'], out['chance'] = mean(ll), mean(ch)
    return out


L = {k: learner(r) for k, r in [
    ('dqn_step', 'idqn_p4_step'), ('dqn_flow', 'idqn_p4'), ('dqn_fail', 'idqn_p4_fail'),
    ('dqn_rh', 'idqn_p4_rh'), ('dqn_rhf', 'idqn_p4_rhf'),
    ('ac_lc_fix', 'ac_local_p4'), ('ac_cc_fix', 'ac_central_p4'),
    ('ac_lc', 'ac_local_rhf'), ('ac_cc', 'ac_central_rhf'),
    ('ac_lc_duel', 'ac_local_duel_rhf'), ('ac_cc_duel', 'ac_central_duel_rhf')]}   # GNN rows dropped (D25)
NUM['learners'] = L


def m(d, k):
    return mean(d.get(k, []))


# ── T5: algorithm x credit (fixed hotspot, no failures in training) ──────────────
p4 = {n: rules3[n].get('policy') for n in NS}
rows = [['MADDPG-LC', 'per-agent step', fmt(p4[0]), fmt(p4[4]), fmt(p4[8]),
         fmt(fc['fail0']['policy']['least_loaded'], 0, True), fmt(fc['fail0']['policy']['chance'], 0, True)],
        ['DQN', 'per-agent step', fmt(m(L['dqn_step'], 0)), fmt(m(L['dqn_step'], 4)), fmt(m(L['dqn_step'], 8)),
         fmt(L['dqn_step']['ll'], 0, True), fmt(L['dqn_step']['chance'], 0, True)]]
for name, k in [('MADDPG-LC', 'ac_lc_fix'), ('MADDPG-CC', 'ac_cc_fix'), ('DQN', 'dqn_flow')]:
    rows.append([name, 'per decision', fmt(m(L[k], 0)), fmt(m(L[k], 4)), fmt(m(L[k], 8)),
                 fmt(L[k]['ll'], 0, True), fmt(L[k]['chance'], 0, True)])
rows.append('MID')
for name, k in [('Greedy', 'greedy'), ('Greedy, 2 steps old', 'greedy_stale2'),
                ('Greedy, 4 steps old', 'greedy_stale4'), ('ECMP', 'random'), ('Shortest path', 'sp')]:
    fck = {'greedy': 'greedy', 'greedy_stale2': 'greedy_stale2', 'greedy_stale4': 'greedy_stale4',
           'random': 'random'}.get(k)
    llr = fc['fail0'].get(fck, {}) if fck else {}
    rows.append([name, '--', fmt(rules3[0].get(k)), fmt(rules3[4].get(k)), fmt(rules3[8].get(k)),
                 fmt(llr.get('least_loaded'), 0, True), fmt(llr.get('chance'), 0, True)])
write_table('T5_credit', ['Learner', 'Credit', '$n=0$', '$n=4$', '$n=8$', 'Least-loaded', 'Chance'], rows)

# ── T6: architecture (changing hotspot + failures in training) ───────────────────
shA = {n: ceiling('v2_p4_lc', n, 'eval_shiftA') for n in (0, 4)}
shB = {n: ceiling('v2_p4_lc', n, 'eval_shiftB') for n in (0, 4)}
NUM['rules_shift'] = {'A': shA, 'B': shB}
rows = []
for name, k, run in [('LC, simple', 'ac_lc', 'ac_local_rhf'), ('CC, simple', 'ac_cc', 'ac_central_rhf'),
                     ('LC, duelling', 'ac_lc_duel', 'ac_local_duel_rhf'),
                     ('CC, duelling', 'ac_cc_duel', 'ac_central_duel_rhf'),
                     ('DQN (control)', 'dqn_rhf', 'idqn_p4_rhf')]:
    d = L[k]
    a0, a4 = mean(seeds(run, '_shiftA', 'fail0')), mean(seeds(run, '_shiftA', 'fail4'))
    b0, b4 = mean(seeds(run, '_shiftB', 'fail0')), mean(seeds(run, '_shiftB', 'fail4'))
    NUM[f'shift/{k}'] = dict(A0=a0, A4=a4, B0=b0, B4=b4)
    rows.append([name, fmt(m(d, 0)), fmt(m(d, 4)), fmt(m(d, 8)), fmt(m(d, 'fail0_stale2')),
                 fmt(a0), fmt(a4), fmt(b0), fmt(b4)])
rows.append('MID')
for name, k in [('Greedy', 'greedy'), ('Greedy, 2 steps old', 'greedy_stale2'), ('ECMP', 'random'),
                ('Shortest path', 'sp')]:
    rows.append([name, fmt(rules3[0].get(k)), fmt(rules3[4].get(k)), fmt(rules3[8].get(k)),
                 '--',
                 fmt(shA[0].get(k)), fmt(shA[4].get(k)), fmt(shB[0].get(k)), fmt(shB[4].get(k))])
write_table('T6_architecture', ['MADDPG variant', '$n=0$', '$n=4$', '$n=8$', 'Stale$_2$',
                                'A, $0$', 'A, $4$', 'B, $0$', 'B, $4$'], rows)

# ── T7: what is learned (observation ablations) ──────────────────────────────────
rows = []
for name, k, run in [('DQN, fixed hotspot', 'dqn_flow', 'idqn_p4'),
                     ('DQN, changing hotspot', 'dqn_rh', 'idqn_p4_rh'),
                     ('MADDPG-LC', 'ac_lc', 'ac_local_rhf'), ('MADDPG-CC', 'ac_cc', 'ac_central_rhf'),
                     ('MADDPG-CC, duelling', 'ac_cc_duel', 'ac_central_duel_rhf')]:   # GNN row dropped (D25)
    real0, real4 = m(L[k], 0), m(L[k], 4)
    sa0, sa4 = mean(seeds(run, '_shuffled_all', 'fail0')), mean(seeds(run, '_shuffled_all', 'fail4'))
    sp0 = mean(seeds(run, '_shuffled', 'fail0'))
    lls = mean(seeds(run, '_shuffled_all', 'fail0', 'least_loaded'))
    NUM[f'ablation/{k}'] = dict(real0=real0, real4=real4, all0=sa0, all4=sa4, path0=sp0,
                               ll=L[k]['ll'], ll_shuffled=lls, chance=L[k]['chance'])
    rows.append([name, fmt(real0), fmt(sp0), fmt(sa0), fmt(real4), fmt(sa4),
                 fmt(L[k]['ll'], 0, True), fmt(lls, 0, True), fmt(L[k]['chance'], 0, True)])
write_table('T7_ablation', [r' & \multicolumn{3}{c}{$n=0$} & \multicolumn{2}{c}{$n=4$} & \multicolumn{3}{c}{Least-loaded} \\ Learner', 'Real', 'Path$^{s}$', 'All$^{s}$', 'Real', 'All$^{s}$',
                            'LL', 'LL$^{s}$', 'Chance'], rows)

# ── T8: generalisation to unseen demand ──────────────────────────────────────────
rows = []
for name, k, run in [('DQN, fixed hotspot', 'dqn_flow', 'idqn_p4'),
                     ('DQN, fixed hotspot + failures', 'dqn_fail', 'idqn_p4_fail'),
                     ('DQN, changing hotspot', 'dqn_rh', 'idqn_p4_rh'),
                     ('DQN, changing hotspot + failures', 'dqn_rhf', 'idqn_p4_rhf'),
                     ('MADDPG-LC, fixed hotspot', 'ac_lc_fix', 'ac_local_p4'),
                     ('MADDPG-CC, fixed hotspot', 'ac_cc_fix', 'ac_central_p4'),
                     ('MADDPG-LC, changing hotspot + failures', 'ac_lc', 'ac_local_rhf'),
                     ('MADDPG-CC, changing hotspot + failures', 'ac_cc', 'ac_central_rhf')]:
    vals = [m(L[k], 0), m(L[k], 4)] + [mean(seeds(run, t, f'fail{n}')) for t in ('_shiftA', '_shiftB')
                                        for n in (0, 4)]
    NUM[f'generalisation/{k}'] = vals
    rows.append([name] + [fmt(x) for x in vals])
rows.append('MID')
for name, k in [('Greedy', 'greedy'), ('Greedy, 2 steps old', 'greedy_stale2'), ('ECMP', 'random'),
                ('MADDPG-LC, step reward', 'policy')]:
    rows.append([name, fmt(rules3[0].get(k)), fmt(rules3[4].get(k)), fmt(shA[0].get(k)), fmt(shA[4].get(k)),
                 fmt(shB[0].get(k)), fmt(shB[4].get(k))])
write_table('T8_generalisation', ['Learner and training demand', 'Orig., $0$', 'Orig., $4$', 'A, $0$',
                                  'A, $4$', 'B, $0$', 'B, $4$'], rows)

# ── TA_ci: intervals for the headline differences (A050, D32) ────────────────────
# Learner cells use the per-episode PDRs when the eval saved them (pdr_series, D32):
# hierarchical bootstrap, seeds resampled per learner (jointly when the two sides are
# the same model, e.g. shuffled vs real), episodes resampled jointly on both sides
# because every policy saw the same traffic per episode index. Per-episode learner data
# comes from host_data/results/D32ci (tools/d32_build.py). Without it the interval is
# the seed range of the difference ('seed-range'), and a warning is printed.
import numpy as np
NB, CI_SEED = 5000, 20261202


def cell(run, tag, key):
    """Per-seed data of a learner cell: per-episode lists from the D32ci re-evaluation
    (tools/d32_build.py: every mean equals the original's), else the original's own, else seed means."""
    for r_ in (os.path.join('D32ci', run), run):
        s = seeds(r_, tag, key, 'pdr_series')
        if s and all(s):
            return s
    return seeds(run, tag, key)


def rule_cell(n, k, sub='eval_3x', run='v2_p4_lc'):
    p = os.path.join(R, run, sub, f'n_{n}', 'damage_ceiling.json')
    s = load(os.path.relpath(p, R)).get(k, {}).get('pdr_series') if os.path.exists(p) else None
    return [s] if s else []


def delta_ci(a, b, same_model=False):
    if not a or not b:
        return None
    if all(isinstance(x, list) for x in a + b) and len({len(x) for x in a + b}) == 1:
        A, Bv = np.array(a, float), np.array(b, float)
        rng, ne, draws = np.random.default_rng(CI_SEED), A.shape[1], np.empty(NB)
        for i in range(NB):
            e = rng.integers(0, ne, ne)
            sa = rng.integers(0, len(A), len(A))
            sb = sa if same_model else rng.integers(0, len(Bv), len(Bv))
            draws[i] = A[sa][:, e].mean() - Bv[sb][:, e].mean()
        est, (lo, hi), how = A.mean() - Bv.mean(), np.percentile(draws, [2.5, 97.5]), 'episode'
    else:
        am = [float(np.mean(x)) for x in a]
        bm = [float(np.mean(x)) for x in b]
        est = mean(am) - mean(bm)
        d = [x - y for x, y in zip(am, bm)] if same_model else [x - y for x in am for y in bm]
        lo, hi, how = min(d), max(d), 'seed-range'
    return dict(delta=float(est), lo=float(lo), hi=float(hi), method=how, seeds=[len(a), len(b)],
                includes_zero=bool(lo <= 0 <= hi))


NUM['ci'] = {}
TA_rows = []


def head(name, a, b, same_model=False):
    r = delta_ci(a, b, same_model)
    if r:
        NUM['ci'][name] = r
        TA_rows.append([name + (r' $\dagger$' if r['includes_zero'] else ''), f"{r['delta']:+.2f}",
                     f"[{r['lo']:+.2f}, {r['hi']:+.2f}]", r['method']])


for n in (0, 4, 8):
    head(f'DQN, per decision $-$ step, $n={n}$', cell('idqn_p4', '', f'fail{n}'), cell('idqn_p4_step', '', f'fail{n}'))
    head(f'MADDPG-LC, per decision $-$ step, $n={n}$', cell('ac_local_p4', '', f'fail{n}'), rule_cell(n, 'policy'))
TA_rows.append('MID')
for name, run in [('MADDPG-LC, fixed', 'ac_local_p4'), ('MADDPG-CC, fixed', 'ac_central_p4'),
                  ('DQN, fixed', 'idqn_p4'), ('MADDPG-LC, changing+fail', 'ac_local_rhf'),
                  ('MADDPG-CC, changing+fail', 'ac_central_rhf'), ('DQN, changing+fail', 'idqn_p4_rhf')]:
    for n in (0, 4, 8):
        head(f'{name} $-$ ECMP, $n={n}$', cell(run, '', f'fail{n}'), rule_cell(n, 'random'))
        head(f'{name} $-$ greedy, $n={n}$', cell(run, '', f'fail{n}'), rule_cell(n, 'greedy'))
TA_rows.append('MID')
for name, run in [('DQN, fixed', 'idqn_p4'), ('DQN, changing', 'idqn_p4_rh'),
                  ('MADDPG-LC, changing+fail', 'ac_local_rhf'), ('MADDPG-CC, changing+fail', 'ac_central_rhf'),
                  ('MADDPG-CC duelling, changing+fail', 'ac_central_duel_rhf')]:
    for n in (0, 4):
        head(f'{name}: all$^{{s}}$ $-$ real, $n={n}$', cell(run, '_shuffled_all', f'fail{n}'),
             cell(run, '', f'fail{n}'), same_model=True)
# ── T11g: Geant2012 10x, step vs per-decision credit (E040 stage 2, K27, D34) ─────
# Step arm: run_eval.sh ceilings. Flow arm and its ECMP/greedy: P3 re-evaluation in
# idqn_control (D32ci/E040s2/flow, eval/fail<n>/rules). Both pipelines replay the same
# traffic: the ECMP and greedy per-episode series are identical in the two, so every row
# is on the same 20 episodes.
GF = 'D32ci/E040s2/flow/ac_local_seed{s}.json'


def p3_rule(n, k):
    return [json.load(open(os.path.join(R, GF.format(s=s))))['eval'][f'fail{n}']['rules'][k] for s in range(3)]


geant = {'step': {}, 'flow': {}, 'ecmp': {}, 'greedy': {}}
for n in (0, 4, 8):
    cs = [ceiling(f'E040s2_step_s{s}', n, 'E040s2_eval') for s in range(3)]
    geant['step'][n] = [c['policy'] for c in cs if c]
    geant['flow'][n] = seeds('E040s2/flow', '', f'fail{n}')
    pe, pg = p3_rule(n, 'random+flow'), p3_rule(n, 'greedy')
    assert max(x['pdr'] for x in pe) - min(x['pdr'] for x in pe) < 1e-9, 'P3 ECMP differs across seeds'
    geant['ecmp'][n], geant['greedy'][n] = pe[0]['pdr'], pg[0]['pdr']
    assert abs(geant['ecmp'][n] - mean([c['random+flow'] for c in cs])) < 1e-6, 'pipelines saw different traffic'
geant['flow_shuffled_all0'] = seeds('E040s2/flow', '_shuffled_all', 'fail0')
geant['flow_ll0'] = mean(seeds('E040s2/flow', '', 'fail0', 'least_loaded'))
geant['flow_chance0'] = mean(seeds('E040s2/flow', '', 'fail0', 'chance'))
NUM['geant2012_10x'] = geant
write_table('T11g_geant2012', ['Geant2012, $10\\times$', '$n=0$', '$n=4$', '$n=8$'], [
    ['MADDPG-LC, step reward'] + [fmt(mean(geant['step'][n])) for n in (0, 4, 8)],
    ['MADDPG-LC, per decision'] + [fmt(mean(geant['flow'][n])) for n in (0, 4, 8)],
    'MID',
    ['ECMP'] + [fmt(geant['ecmp'][n]) for n in (0, 4, 8)],
    ['Greedy'] + [fmt(geant['greedy'][n]) for n in (0, 4, 8)],
], note='E040 s2; 3 seeds each; all rows on the same 20 eval episodes (P3, D34)')

# E042 (K30): step reward of the placement step on live decisions only, SP-86 3x, n=0.
# A = DQN gamma 0, C = MADDPG-LC gamma 0. B (DQN gamma 0.95) diverged: not quoted.
cd = {}
for arm in ('A', 'C'):
    v = [seeds(f'E042/{arm}_s{s}')[0] for s in (0, 1, 2) if seeds(f'E042/{arm}_s{s}')]
    cd[arm] = dict(seeds=v, mean=mean(v),
                   ll=mean([seeds(f'E042/{arm}_s{s}', field='least_loaded')[0] for s in (0, 1, 2)]),
                   chance=mean([seeds(f'E042/{arm}_s{s}', field='chance')[0] for s in (0, 1, 2)]))
NUM['credit_decomposition'] = cd


# ── T4 part 2: static table, failures, Deltacom, mechanism, DRL-OR-style ─────────
N3 = (0, 4, 8)


def ev(path, key='fail0', field='pdr'):
    """One value of an idqn_control result file (path relative to R), None if absent."""
    p = os.path.join(R, path)
    if not os.path.exists(p):
        return None
    return json.load(open(p))['eval'].get(key, {}).get(field)


def evs(pattern, key='fail0', field='pdr'):
    """Per-seed values over s = 0, 1, 2; pattern contains {s}."""
    return [x for x in (ev(pattern.format(s=s), key, field) for s in range(3)) if x is not None]


def rules_at(run, sub, ks=('random+flow', 'greedy', 'greedy_stale2', 'table')):
    return {k: [ceiling(run, n, sub).get(k) for n in N3] for k in ks}


RS, RD = rules_at('v2_p4_lc', 'E026b_sp'), rules_at('v2_dc_lc', 'E026b_dc')
NUM['rules_sp_3x'], NUM['rules_dc_8x'] = RS, RD
# Deltacom step MADDPG-LC: E020 (seed 42, eval_8x) + E037 (seeds 1, 2); same eval episodes as the rules.
dc_step = {n: [ceiling('v2_dc_lc', n, 'eval_8x').get('policy')] +
           [ceiling(f'v2_dc_lc_s{s}', n, 'E037_eval').get('policy') for s in (1, 2)] for n in N3}
NUM['dc_step_lc'] = dc_step


def lv(run):
    """Learner means at n = 0/4/8: idqn_control dir name, or a per-seed file pattern with {s}."""
    if '{s}' in run:
        return [mean(evs(run, f'fail{n}')) for n in N3]
    return [mean(seeds(run, '', f'fail{n}')) for n in N3]


# ── T9_static: searched static table vs learners, training demand and shifts (K11, K20, K25) ──
T9, rows = {}, []
TOP = {'sp': ('SP-86, $3\\times$', 'v2_p4_lc', RS,
              [('MADDPG-LC, per decision', 'ac_local_p4'), ('MADDPG-CC, per decision', 'ac_central_p4'),
               ('DQN, per decision', 'idqn_p4')]),
       'dc': ('Deltacom, $8\\times$', 'v2_dc_lc', RD,
              [('MADDPG-LC, per decision', 'dc_ac_local_fix'), ('MADDPG-CC, per decision', 'dc_ac_central_fix'),
               ('DQN, per decision', 'E030/dcC_s{s}/idqn_seed{s}.json')])}
for t, (title, run, RR, lrn) in TOP.items():
    if rows:
        rows.append('MID')
    rows.append([f'\\emph{{{title}}}'] + [''] * 5)
    sh = lambda k, x: ceiling(run, 0, f'E036_{t}_shift{x}').get(k)
    for name, r in lrn:
        v = lv(r) + ([None, None] if '{s}' in r else [mean(seeds(r, f'_shift{x}', 'fail0')) for x in 'AB'])
        T9[f'{t}/{name}'] = v
        rows.append([name] + [fmt(x) for x in v])
    for name, k, extra in [('Searched table', 'table', True), ('Greedy', 'greedy', True),
                           ('ECMP', 'random+flow', True)]:
        v = RR[k] + [sh(k, 'A'), sh(k, 'B')]
        T9[f'{t}/{name}'] = v
        rows.append([name] + [fmt(x) for x in v])
        if k == 'table':
            v = [ceiling(run, n, f'E031_{t}').get('table') for n in N3] + [None, None]
            T9[f'{t}/table_failure_aware'] = v
            rows.append(['Searched table, $n\\in\\{0,4\\}$'] + [fmt(x) for x in v])
NUM['T9_static'] = T9
write_table('T9_static', ['', '$n=0$', '$n=4$', '$n=8$', 'A, $0$', 'B, $0$'], rows,
            note='tables searched on the training demand at n=0 (E026) or n in {0,4} (E031, Deltacom: 0 changes); '
                 'table/rule rows 20 paired eps (E026b, E031, E036); learners 3 seeds')

# ── T10_failure: failure-trained learners, SP-86 3x (E032 p4f = E018 nets; E034) (K14, K21) ──
# Real and shuffled: the same re-evaluation (base/all files, same episodes). Own table: the
# learner's table extracted at that n, evaluated as a rule on the same episodes.
T10, rows = {}, []
for name, d, pre, tab in [('DQN, fixed hotspot', 'E032/p4f_s{s}', 'idqn_seed{s}', 'E032_tab_p4f'),
                          ('DQN, changing hotspot', 'E034/dqn_s{s}', 'idqn_seed{s}', 'E034_tab_dqn'),
                          ('MADDPG-LC, changing hotspot', 'E034/lc_s{s}', 'ac_local_seed{s}', 'E034_tab_lc'),
                          ('MADDPG-CC, changing hotspot', 'E034/cc_s{s}', 'ac_central_seed{s}', 'E034_tab_cc')]:
    r = {}
    for n in N3:
        real = evs(f'{d}/{pre}_base.json', f'fail{n}')
        alls = evs(f'{d}/{pre}_all.json', f'fail{n}')
        tabs = [ceiling('v2_p4_lc', n, f'{tab}_s{s}_n{n}').get('table') for s in range(3)]
        r[n] = dict(real=real, all=alls, table=tabs,
                    d_all=[a - b for a, b in zip(alls, real)],
                    d_table=[a - b for a, b in zip(tabs, real) if a is not None])
    T10[name] = r
    rows.append([name] + [fmt(mean(r[n]['real'])) for n in N3] +
                [f"{mean(r[n]['d_all']):+.1f}" for n in (4, 8)] +
                [f"{mean(r[n]['d_table']):+.1f}" for n in (4, 8)])
rows.append('MID')
for name, v in [('Greedy', RS['greedy']), ('ECMP', RS['random+flow']),
                ('Searched table, $n\\in\\{0,4\\}$', [ceiling('v2_p4_lc', n, 'E031_sp').get('table') for n in N3])]:
    rows.append([name] + [fmt(x) for x in v] + ['--'] * 4)
NUM['T10_failure'] = T10
write_table('T10_failure', [r' & \multicolumn{3}{c}{PDR} & \multicolumn{2}{c}{All$^{s}-$real} & '
                            r'\multicolumn{2}{c}{Own table$-$real} \\ Learner (trained with failures)',
                            '$n=0$', '$n=4$', '$n=8$', '$n=4$', '$n=8$', '$n=4$', '$n=8$'], rows,
            note='3 seeds x 20 paired eps; real/shuffle from E032 (p4f) and E034 re-evaluations')

# ── T11_deltacom: Deltacom 8x, every learner vs rules (K10, K11, E037) ───────────
T11, rows = {}, []
for item in [('MADDPG-LC, step reward', [mean(dc_step[n]) for n in N3]),
                ('MADDPG-LC, per decision', lv('dc_ac_local_fix')),
                ('MADDPG-CC, per decision', lv('dc_ac_central_fix')),
                ('DQN, per decision', lv('E030/dcC_s{s}/idqn_seed{s}.json')),
                ('MADDPG-LC, per decision, changing+fail', lv('dc_ac_local_rhf')),
                ('MADDPG-CC, per decision, changing+fail', lv('dc_ac_central_rhf')),
                ('DQN, DRL-OR-style', lv('E028/dc_s{s}/idqn_seed{s}.json')),
                'MID',
                ('Searched table', RD['table']), ('Greedy', RD['greedy']),
                ('Greedy, 2 steps old', RD['greedy_stale2']), ('ECMP', RD['random+flow'])]:
    if item == 'MID':
        rows.append('MID')
        continue
    T11[item[0]] = item[1]
    rows.append([item[0]] + [fmt(x) for x in item[1]])
NUM['T11_deltacom'] = T11
write_table('T11_deltacom', ['Deltacom, $8\\times$', '$n=0$', '$n=4$', '$n=8$'], rows,
            note='learners 3 seeds (step: E020 seed 42 + E037 seeds 1,2); rules and table 20 paired eps (E026b)')

# ── T12_mechanism: own-flow optimum vs system optimum, and warm starts (K17, K18, K23) ──
# E025/E027: the table each agent's own-flow outcome prefers, applied by all agents.
# E026b credit: replaying the search's changes (own-flow table -> system table), each change's
# system gain and the gain on the changing agent's own flows (CRN, 20 eps).
# E030 (DQN) / E039 (MADDPG-LC): flow credit, warm-started on the searched table, end of training.
def track_end(pattern, f='pdr'):
    return mean([json.load(open(os.path.join(R, pattern.format(s=s))))['track'][-1][f] for s in range(3)])


T12 = {}
e027 = [ceiling('v2_dc_lc', 0, d).get('table') - ceiling('v2_dc_lc', 0, d).get('random+flow')
        for d in ('E025_v2_deltacom', 'E027_A_s602', 'E027_B_s601', 'E027_B_s602')]
own_tab = {'dc': ceiling('v2_dc_lc', 0, 'E025_v2_deltacom').get('table'),
           'sp': ceiling('v2_p3_lc_w05', 0, 'E025_v2_pilot4_lc').get('table')}
cr = {t: load(f'E026b/credit_{t}.json')['changes'] for t in ('dc', 'sp')}
T12['own_table_pdr'] = own_tab
T12['own_table_minus_ecmp_dc_4cells'] = e027
for t in ('dc', 'sp'):
    c = cr[t]
    T12[f'credit_{t}'] = dict(n=len(c), system=sum(x['system_gain_pp'] for x in c),
                              own=sum(x['own_gain_pp'] for x in c),
                              own_negative=sum(x['own_gain_pp'] < 0 for x in c))
warm = {'dqn_dc': (track_end('E030/dcW_s{s}/idqn_seed{s}.json'), track_end('E030/dcW_s{s}/idqn_seed{s}.json', 'table_agree'),
                   mean(evs('E030/dcW_s{s}/idqn_seed{s}.json'))),
        'dqn_sp': (track_end('E030/spW_s{s}/idqn_seed{s}.json'), track_end('E030/spW_s{s}/idqn_seed{s}.json', 'table_agree'),
                   mean(evs('E030/spW_s{s}/idqn_seed{s}.json'))),
        'lc_dc': (track_end('E039/dcW_lc_s{s}/ac_local_seed{s}.json'),
                  track_end('E039/dcW_lc_s{s}/ac_local_seed{s}.json', 'table_agree'),
                  mean(evs('E039/dcW_lc_s{s}/ac_local_seed{s}.json'))),
        'lc_sp': (track_end('E039/spW_lc_s{s}/ac_local_seed{s}.json'),
                  track_end('E039/spW_lc_s{s}/ac_local_seed{s}.json', 'table_agree'),
                  mean(evs('E039/spW_lc_s{s}/ac_local_seed{s}.json')))}
T12['warm'] = warm
NUM['T12_mechanism'] = T12
cnt = lambda t: f"{T12[f'credit_{t}']['n']}"
write_table('T12_mechanism', ['$n=0$', 'Deltacom, $8\\times$', 'SP-86, $3\\times$'], [
    ['ECMP', fmt(RD['random+flow'][0]), fmt(RS['random+flow'][0])],
    ["Own-flow table, all agents", fmt(own_tab['dc']), fmt(own_tab['sp'])],
    ['Searched (system) table', fmt(RD['table'][0]), fmt(RS['table'][0])],
    'MID',
    ['Search changes', cnt('dc'), cnt('sp')],
    ['\\quad system gain (pp)', f"{T12['credit_dc']['system']:+.1f}", f"{T12['credit_sp']['system']:+.1f}"],
    ["\\quad gain on the agent's own flows (pp)", f"{T12['credit_dc']['own']:+.1f}", f"{T12['credit_sp']['own']:+.1f}"],
    'MID',
    ['Warm start on table, DQN: PDR', fmt(warm['dqn_dc'][2]), fmt(warm['dqn_sp'][2])],
    ['\\quad agreement with table, end', fmt(warm['dqn_dc'][1], 2), fmt(warm['dqn_sp'][1], 2)],
    ['Warm start on table, MADDPG-LC: PDR', fmt(warm['lc_dc'][2]), fmt(warm['lc_sp'][2])],
    ['\\quad agreement with table, end', fmt(warm['lc_dc'][1], 2), fmt(warm['lc_sp'][1], 2)],
], note='own-flow table: E025 (Deltacom table-ECMP over 4 export x eval-seed cells in numbers.json, E027); '
        'changes: E026b credit replay, 20 eps CRN; warm start: E030/E039, 3 seeds, final eval and last track point')

# ── T13_drlor: DRL-OR-style DQN (flow credit + SP pretraining + SP fallback) (K19, K29) ──
# Levels: E028 in-script eval (trained link order). Fallback removed at evaluation:
# n=0 SP-86 in native order (K29check, K29: +0.78); other cells E033 nofb - E032 base
# (both build order, same episodes). Fallback share and whole-obs shuffle: E032.
T13, rows = {}, []
for t, title, cfg in [('sp', 'SP-86, $3\\times$', 'sp'), ('dc', 'Deltacom, $8\\times$', 'dc')]:
    lev = lv(f'E028/{t}_s{{s}}/idqn_seed{{s}}.json')
    base = {n: evs(f'E032/{t}_s{{s}}/idqn_seed{{s}}_base.json', f'fail{n}') for n in N3}
    nofb = {n: evs(f'E033/nofb_{t}_s{{s}}/idqn_seed{{s}}_nofb.json', f'fail{n}') for n in N3}
    dfb = {n: [a - b for a, b in zip(nofb[n], base[n])] for n in N3}
    if t == 'sp':
        k29 = evs('K29check/E028_sp_nofb/idqn_seed{s}_k29.json')
        dfb[0] = [a - b for a, b in zip(k29, evs('E028/sp_s{s}/idqn_seed{s}.json'))]
    fbs = mean(evs(f'E032/{t}_s{{s}}/idqn_seed{{s}}_base.json', 'fail0', 'fallback_override'))
    sh = mean([a - b for a, b in zip(evs(f'E032/{t}_s{{s}}/idqn_seed{{s}}_all.json'), base[0])])
    T13[t] = dict(level=lev, d_nofb=dfb, fallback_share=fbs, d_shuffle_all0=sh)
    if rows:
        rows.append('MID')
    rows.append([f'\\emph{{{title}}}'] + [''] * 5)
    rows.append(['DRL-OR-style DQN'] + [fmt(x) for x in lev] + [fmt(fbs, 0, True), f'{sh:+.1f}'])
    rows.append(['\\quad fallback removed at evaluation'] + [f'{mean(dfb[n]):+.1f}' for n in N3] + ['--', '--'])
    if t == 'sp':
        rows.append(['\\quad retrained without fallback'] + [fmt(x) for x in lv('E033/train_sp_s{s}/idqn_seed{s}.json')] + ['--', '--'])
        rows.append(['DQN, per decision, changing+fail'] + [fmt(x) for x in lv('idqn_p4_rhf')] + ['--', '--'])
    R_ = RS if t == 'sp' else RD
    rows.append(['ECMP'] + [fmt(x) for x in R_['random+flow']] + ['--', '--'])
    rows.append(['Greedy'] + [fmt(x) for x in R_['greedy']] + ['--', '--'])
NUM['T13_drlor'] = T13
write_table('T13_drlor', ['', '$n=0$', '$n=4$', '$n=8$', 'Fallback (\\%)', 'All$^{s}-$real'], rows,
            note='3 seeds x 20 eps; SP-86 n=0 fallback removal in native link order (K29), other removal cells build order (E033-E032)')


# ── TA_ci, part 2: differences behind sections VI G-K (T9-T13, T11g) ─────────────
# Geant2012 cells have per-episode data (episode bootstrap). The other learner files keep
# means only: seed-range intervals (rule sides enter as their mean).
def ser(run, sub, n, k):
    c = os.path.join(R, run, sub, f'n_{n}', 'damage_ceiling.json')
    d = load(os.path.relpath(c, R)) if os.path.exists(c) else {}
    v = d.get(k, {})
    return v.get('pdr_series') or ([v['mean_end_to_end_pdr']] if v else None)


def step_ser(run, sub, n):
    v = ser(run, sub, n, 'policy')
    return v


_NPART1 = len(NUM['ci'])   # part-1 rows should all have per-episode data (D32)
TA_rows.append('MID')
for n in (0, 4, 8):
    st_ = [step_ser(f'E040s2_step_s{s}', 'E040s2_eval', n) for s in range(3)]
    fl_ = cell('E040s2/flow', '', f'fail{n}')
    head(f'Geant2012: per decision $-$ step, $n={n}$', fl_, st_)
    head(f'Geant2012: per decision $-$ ECMP, $n={n}$', fl_, [p3_rule(n, 'random+flow')[0]['pdr_series']])
    head(f'Geant2012: step $-$ ECMP, $n={n}$', st_, [p3_rule(n, 'random+flow')[0]['pdr_series']])
TA_rows.append('MID')
for n in (0, 4, 8):
    dstep = [ser('v2_dc_lc', 'eval_8x', n, 'policy')] + [ser(f'v2_dc_lc_s{s}', 'E037_eval', n, 'policy') for s in (1, 2)]
    head(f'Deltacom LC: per decision $-$ step, $n={n}$', seeds('dc_ac_local_fix', '', f'fail{n}'), dstep)
    head(f'Deltacom LC per decision $-$ ECMP, $n={n}$', seeds('dc_ac_local_fix', '', f'fail{n}'),
         [ser('v2_dc_lc', 'E026b_dc', n, 'random+flow')])
    head(f'Deltacom: table $-$ LC per decision, $n={n}$', [ser('v2_dc_lc', 'E026b_dc', n, 'table')],
         seeds('dc_ac_local_fix', '', f'fail{n}'))
head('Deltacom: DQN warm start $-$ ECMP, $n=0$', evs('E030/dcW_s{s}/idqn_seed{s}.json'),
     [ser('v2_dc_lc', 'E026b_dc', 0, 'random+flow')])
head('Deltacom: LC warm start $-$ ECMP, $n=0$', evs('E039/dcW_lc_s{s}/ac_local_seed{s}.json'),
     [ser('v2_dc_lc', 'E026b_dc', 0, 'random+flow')])
head('SP-86: table $-$ LC per decision, $n=0$', [ser('v2_p4_lc', 'E026b_sp', 0, 'table')], seeds('ac_local_p4', '', 'fail0'))
TA_rows.append('MID')
for name, r in T10.items():
    for n in (4, 8):
        head(f'{name}, failures: all$^{{s}}$ $-$ real, $n={n}$', r[n]['all'], r[n]['real'], same_model=True)
        head(f'{name}, failures: own table $-$ real, $n={n}$', r[n]['table'], r[n]['real'], same_model=True)
TA_rows.append('MID')
head('DRL-OR-style, SP-86: no fallback $-$ fallback, $n=0$', evs('K29check/E028_sp_nofb/idqn_seed{s}_k29.json'),
     evs('E028/sp_s{s}/idqn_seed{s}.json'), same_model=True)
head('DRL-OR-style, Deltacom: no fallback $-$ fallback, $n=0$', evs('E033/nofb_dc_s{s}/idqn_seed{s}_nofb.json'),
     evs('E032/dc_s{s}/idqn_seed{s}_base.json'), same_model=True)

write_table('TA_ci', ['Difference (PDR points)', r'$\Delta$', '95\\% interval', 'Method'], TA_rows,
            note='dagger: interval includes 0. episode = paired-episode hierarchical bootstrap; '
                 'seed-range = min..max over seed differences (cells without per-episode data)')
_sr = [k for k, v in list(NUM['ci'].items())[:_NPART1] if v['method'] != 'episode']
if _sr:
    print(f'WARNING: {len(_sr)} TA_ci intervals have no per-episode data (seed-range); run tools/d32_build.py:', _sr[:5])


os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'numbers.json'), 'w') as f:
    json.dump(NUM, f, indent=1, default=str)

# ── figures ──────────────────────────────────────────────────────────────────────
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    print('matplotlib not available: tables and numbers written, figures skipped')
    sys.exit(0)
os.makedirs(os.path.join(OUT, 'figures'), exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3, 'pdf.fonttype': 42})

# F1: granularity
fig, axs = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
for ax, load_ in zip(axs, (2.0, 3.0)):
    g = [r for r in gran if r['load'] == load_]
    ks = [r['k'] for r in g]
    for key, lab, sty in [('greedy', 'Greedy', 'C0-o'), ('greedy_stale4', 'Greedy, 4 steps old', 'C0--^'),
                          ('random', 'ECMP', 'C1-s'), ('sp', 'Shortest path', 'k:d')]:
        ax.plot(ks, [r[key] for r in g], sty, label=lab, ms=4)
    ax.set_xscale('log', base=2); ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel('flow granularity $k$'); ax.set_title(f'{load_:g}$\\times$ load')
axs[0].set_ylabel('PDR (%)'); axs[0].legend(fontsize=7, loc='lower right')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'F1_granularity.pdf')); plt.close(fig)

# F2: algorithm x credit vs failures
fig, ax = plt.subplots(figsize=(3.5, 2.8))
series = [('Greedy', [rules3[n]['greedy'] for n in NS], 'C0-o'),
          ('Greedy, 2 steps old', [rules3[n]['greedy_stale2'] for n in NS], 'C0--^'),
          ('ECMP', [rules3[n]['random'] for n in NS], 'C1-s'),
          ('MADDPG-LC, step reward', [p4[n] for n in NS], 'C3:x'),
          ('DQN, step reward', [m(L['dqn_step'], n) for n in NS], 'C7:+')]
for lab, k, sty in [('MADDPG-LC, per decision', 'ac_lc_fix', 'C2-D'), ('DQN, per decision', 'dqn_flow', 'C4-v')]:
    if L[k].get(0):
        series.append((lab, [m(L[k], n) for n in NS], sty))
for lab, ys, sty in series:
    ax.plot(NS, ys, sty, label=lab, ms=4)
ax.set_xlabel('failed links $n$'); ax.set_ylabel('PDR (%)'); ax.legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'F2_credit.pdf')); plt.close(fig)

# F3: generalisation (n=0)
fig, ax = plt.subplots(figsize=(7, 2.6))
groups = [('DQN\nfixed', 'dqn_flow', 'idqn_p4'), ('DQN\nchanging', 'dqn_rh', 'idqn_p4_rh'),
          ('MADDPG-CC\nchanging+fail', 'ac_cc', 'ac_central_rhf')]
labels, vals = [], []
for lab, k, run in groups:
    labels.append(lab)
    vals.append([m(L[k], 0), mean(seeds(run, '_shiftA', 'fail0')), mean(seeds(run, '_shiftB', 'fail0'))])
for lab, key in [('Greedy', 'greedy'), ('Greedy\n2 steps old', 'greedy_stale2'), ('ECMP', 'random')]:
    labels.append(lab)
    vals.append([rules3[0][key], shA[0].get(key), shB[0].get(key)])
import numpy as np
x = np.arange(len(labels))
for i, (cond, col) in enumerate([('trained pattern', 'C0'), ('shift A', 'C1'), ('shift B', 'C2')]):
    ax.bar(x + (i - 1) * 0.27, [v[i] for v in vals], 0.27, label=cond, color=col)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylim(85, 98)
ax.set_ylabel('PDR (%)'); ax.legend(fontsize=7, ncol=3, loc='upper right')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'F3_generalisation.pdf')); plt.close(fig)
# F4: headroom per topology (ECMP, best per-decision learner, searched table, greedy; n = 0/4/8)
fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
for ax, (title, RR, lrn, ylo) in zip(axs, [('SP-86, $3\\times$', RS, T9['sp/MADDPG-LC, per decision'], 78),
                                           ('Deltacom, $8\\times$', RD, T9['dc/MADDPG-LC, per decision'], 60)]):
    ser = [('ECMP', RR['random+flow'], 'C1'), ('MADDPG-LC, per decision', lrn[:3], 'C2'),
           ('Searched table', RR['table'], 'C7'), ('Greedy', RR['greedy'], 'C0')]
    x = np.arange(3)
    for i, (lab, ys, col) in enumerate(ser):
        ax.bar(x + (i - 1.5) * 0.2, ys, 0.2, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels([f'$n={n}$' for n in N3]); ax.set_ylim(ylo, 99 if ylo > 70 else 90)
    ax.set_title(title)
axs[0].set_ylabel('PDR (%)'); axs[1].legend(fontsize=6.5, loc='upper right')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'F4_headroom.pdf')); plt.close(fig)

# F5: warm start on the searched table under flow credit: PDR and agreement with the table
fig, axs = plt.subplots(1, 2, figsize=(7, 2.6), sharex=True)
for lab, pat, sty in [('Deltacom, DQN', 'E030/dcW_s{s}/idqn_seed{s}.json', 'C3-o'),
                      ('Deltacom, DQN, $\\epsilon$ reset', 'E030/dcD_s{s}/idqn_seed{s}.json', 'C3:^'),
                      ('Deltacom, MADDPG-LC', 'E039/dcW_lc_s{s}/ac_local_seed{s}.json', 'C1--s'),
                      ('SP-86, DQN', 'E030/spW_s{s}/idqn_seed{s}.json', 'C0-o'),
                      ('SP-86, MADDPG-LC', 'E039/spW_lc_s{s}/ac_local_seed{s}.json', 'C0--s')]:
    tr = [json.load(open(os.path.join(R, pat.format(s=s))))['track'] for s in range(3)]
    ep = [p['episode'] + 1 for p in tr[0]]
    for ax, f in zip(axs, ('pdr', 'table_agree')):
        ax.plot(ep, [mean([t[i][f] for t in tr]) for i in range(len(ep))], sty, label=lab, ms=3)
axs[0].set_ylabel('PDR (%)'); axs[1].set_ylabel('agreement with table')
for ax in axs:
    ax.set_xlabel('training episode')
axs[1].legend(fontsize=6.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'figures', 'F5_warmstart.pdf')); plt.close(fig)
print('tables, figures and numbers written to', os.path.relpath(OUT))
