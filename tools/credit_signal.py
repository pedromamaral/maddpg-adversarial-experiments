#!/usr/bin/env python3
"""E041 (A052, D34): how much signal does one path decision send to a step-credit vs a flow-credit learner?

Rules only, no training. Under ECMP (random path, pinned per flow) the path choice is randomised, so for
each contested decision the difference between decisions that landed on a least-utilised path and those
that did not is a causal effect (K12 method, as tools/own_flow_effect.py). For each decision:
  ll  chose a least-utilised path
  G   discounted return (gamma, the step pipeline's 0.95) of the deciding agent's step reward from the
      decision step, truncated at episode end  -> what a step-credit learner is rewarded with, i.e.
      _credited_rewards (NOT env.step's out[1], a legacy reward no learner trains on: E041 first run)
  r   delivered share of the decision's own flow  -> what a per-decision (flow) credit learner is rewarded with
SNR_step = |E[G|ll] - E[G|not]| / sd(G);  SNR_flow = |E[r|ll] - E[r|not]| / sd(r);  dilution = SNR_flow / SNR_step.
Also: agents; live_share_k04 (agent-destination pairs with a flow in progress, per step: K04's 'active decisions',
 tools/traffic_granularity.py); placement_share (pairs placing a new flow per step); contested decisions.
Per-episode arrays are saved (.npz next to --out) for the bootstrap in tools/e041_compare.py.

    python tools/credit_signal.py --config configs/v2_pilot4_lc.json --load 3 --out data/results/E041/sp86.json
"""
import argparse
import json
import os
import random
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--src', default=os.path.join(os.path.dirname(__file__), '..', 'src'))
ap.add_argument('--config', required=True)
ap.add_argument('--load', type=float, required=True)
ap.add_argument('--episodes', type=int, default=20)
ap.add_argument('--gamma', type=float, default=0.95)
ap.add_argument('--seed', type=int, default=20240601)
ap.add_argument('--out', default=None)
args = ap.parse_args()
sys.path.insert(0, args.src)
sys.path.insert(0, os.path.join(args.src, 'maddpg_clean'))

from standalone_experiment_runner import (StandaloneExperimentRunner, _credited_rewards,  # noqa: E402
                                          _shared_flow_reward)

TAIL = 20
runner = StandaloneExperimentRunner(args.config, 0, '/tmp/credit_signal')
ae = runner.config.get('attack_eval', {})
T = runner.config['training']['timesteps_per_episode']
env = runner._make_attack_env(ae.get('hotspot') or None)
eng = env.engine
assert eng.pin_paths_default, "needs traffic.pin_paths_per_flow"
hosts, tr = eng.get_all_hosts(), eng.trainable_host_indices
agent_hosts = [hosts[i] for i in tr]
hidx = {h: a for a, h in enumerate(agent_hosts)}
reward_cfg = runner.config.get('reward', {})
A, ND = len(tr), len(eng.topology.access_nodes)

random.seed(args.seed); np.random.seed(args.seed)
rng = random.Random(args.seed + 999)
eps, live, active = [], [], []
for _ in range(args.episodes):
    eng.topology.restore_intact()
    eng.reset_with_load(offered_load_factor=args.load)
    eng.decision_log = []
    R = []
    for _ in range(T):
        acts = [runner._rule_action(hosts[i], 'random', eng, rng) for i in tr]
        out = env.step(runner._build_full_actions(acts, eng.n_total_hosts, tr, eng.n_actions))
        info = out[2]
        R.append(np.asarray(_credited_rewards(info, reward_cfg, agent_hosts,
                                              _shared_flow_reward(info, reward_cfg)), dtype=float))
        active.append(len({(f['src'], f['dst']) for f in eng._active_flows}) / (A * ND))   # K04 definition
    R = np.stack(R)                                   # [T, agents]
    G = np.zeros_like(R)                              # discounted return from each step, per agent
    acc = np.zeros(R.shape[1])
    for t in range(T - 1, -1, -1):
        acc = R[t] + args.gamma * acc
        G[t] = acc
    live.append(len({(d['host'], d['dst'], d['step']) for d in eng.decision_log}) / (T * A * ND))
    rows = []
    for d in eng.decision_log:
        u = np.asarray(d['utils'])
        t = d['step'] - 1                             # engine.step increments time_step first
        assert 0 <= t < T, f"decision step {d['step']} outside 1..{T}"
        if (d['flow_id'] is None or t > T - 1 - TAIL or d['n_distinct'] < 2
                or u.max() - u.min() <= 1e-9 or d['k'] >= len(u)):
            continue
        dl, dr = eng.flow_outcomes.get(d['flow_id'], (0, 0))
        if dl + dr == 0:
            continue
        # cols 0-2: ll, G, r (metric); 3-6: step, agent, distinct paths, number of least-utilised paths (diagnostics)
        rows.append((float(u[d['k']] <= u.min() + 1e-9), G[t, hidx[d['host']]], dl / (dl + dr),
                     t, hidx[d['host']], d['n_distinct'], int((u <= u.min() + 1e-9).sum())))
    eng.decision_log = None
    eps.append(np.array(rows))


def snr(x, ll):
    return abs(x[ll == 1].mean() - x[ll == 0].mean()) / x.std(), x[ll == 1].mean() - x[ll == 0].mean()


allr = np.concatenate(eps)
ll, G, r = allr[:, 0], allr[:, 1], allr[:, 2]
s_step, d_step = snr(G, ll)
s_flow, d_flow = snr(r, ll)
res = {'reward': 'training (_credited_rewards)', 'reward_cfg': {k: v for k, v in reward_cfg.items() if k != '_comment'},
       'config': args.config, 'load': args.load, 'episodes': args.episodes, 'gamma': args.gamma, 'seed': args.seed,
       'agents': A, 'destinations': ND, 'live_share_k04': round(float(np.mean(active)), 5),
       'placement_share': round(float(np.mean(live)), 5),
       'contested_decisions': int(len(allr)), 'least_loaded_share': round(float(ll.mean()), 3),
       'step_effect': round(float(d_step), 4), 'step_sd': round(float(G.std()), 4), 'snr_step': round(float(s_step), 5),
       'flow_effect_pp': round(100 * float(d_flow), 2), 'flow_sd_pp': round(100 * float(r.std()), 2),
       'snr_flow': round(float(s_flow), 5), 'dilution_flow_over_step': round(float(s_flow / s_step), 2) if s_step else None}
print(json.dumps(res, indent=1))
if args.out:
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=1)
    np.savez_compressed(os.path.splitext(args.out)[0] + '.npz', *eps)
