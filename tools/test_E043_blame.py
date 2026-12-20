"""E043 checks for the blame-share log (network_environment.blame_log), run in the docker image.

1. conservation: per episode blamed + self + unflowed == drops, and drops == drop_link_congestion + drop_overflow
2. flag independence: the same seeded episode gives identical PDR / episode stats with the blame log on and off
Usage: python3 tools/test_E043_blame.py --config configs/v2_deltacom.json [--steps N]
"""
import argparse, os, random, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from standalone_experiment_runner import StandaloneExperimentRunner  # noqa: E402


def episode(env, eng, runner, tr, seed, blame, T, load):
    random.seed(seed); np.random.seed(seed)
    eng.topology.restore_intact()
    eng.blame_log = None
    eng.reset_with_load(offered_load_factor=load)
    eng.decision_log = []
    if blame:
        eng._reset_blame()
    rng = np.random.RandomState(seed + 1)
    for _ in range(T):
        acts = [rng.rand(eng.n_actions).astype(np.float32) for _ in tr]   # random paths per (agent, dest)
        env.step(runner._build_full_actions(acts, eng.n_total_hosts, tr, eng.n_actions))
    st = env.get_stats()
    es = eng._episode_stats
    out = {'pdr': float(st.get('end_to_end_pdr', 0.0)),
           'cong': es['drop_link_congestion'], 'ovf': es['drop_overflow'], 'ttl': es['drop_ttl'],
           'outcomes': sorted((k, tuple(v)) for k, v in eng.flow_outcomes.items()),
           'decisions': len(eng.decision_log)}
    if blame:
        out['totals'] = dict(eng.blame_totals)
        out['n_blamed_flows'] = sum(1 for v in eng.blame_log.values() if v > 0)
        out['blame_max'] = max(eng.blame_log.values(), default=0.0)
    eng.decision_log = None
    eng.blame_log = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--steps', type=int, default=0, help='0 = timesteps_per_episode of the config')
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    runner = StandaloneExperimentRunner(a.config, 0, tempfile.mkdtemp())
    cfg = runner.config
    T = a.steps or cfg['training']['timesteps_per_episode']
    load = float(cfg['training'].get('offered_load_factor', 2.0))
    env = runner._make_attack_env(cfg.get('attack_eval', {}).get('hotspot') or None)
    eng = env.engine
    tr = eng.trainable_host_indices
    on = episode(env, eng, runner, tr, a.seed, True, T, load)
    off = episode(env, eng, runner, tr, a.seed, False, T, load)
    t = on['totals']
    ok1 = abs(t['blamed'] + t['self'] + t['unflowed'] - t['drops']) < 1e-6 * max(1.0, t['drops'])
    ok2 = t['drops'] == on['cong'] + on['ovf']
    ok3 = all(on[k] == off[k] for k in ('pdr', 'cong', 'ovf', 'ttl', 'outcomes', 'decisions'))
    print(f"config={a.config} T={T} pdr={on['pdr']:.3f} drops cong/ovf/ttl={on['cong']}/{on['ovf']}/{on['ttl']} "
          f"decisions={on['decisions']} blamed flows={on['n_blamed_flows']} max B={on['blame_max']:.2f}")
    print(f"totals={ {k: round(v, 4) for k, v in t.items()} }")
    print(f"conservation {'PASS' if ok1 else 'FAIL'} | drops==cong+ovf {'PASS' if ok2 else 'FAIL'} | "
          f"on/off identical {'PASS' if ok3 else 'FAIL'}")
    sys.exit(0 if (ok1 and ok2 and ok3) else 1)


if __name__ == '__main__':
    main()
