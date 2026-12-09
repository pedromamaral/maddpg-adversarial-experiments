"""D32 (+P3, D34): job list for eval-only re-runs of every learner cell paper1_tables.py reads.
Reads the existing result JSONs (config, seed, learner, critic, credit, eval keys) and prints one
line per job: '<run> <seed> <ckpt> <final_name> <idqn_control args>'. Run from the repo root.
Usage: python3 tools/d32_plan.py > tools/d32_jobs.txt"""
import glob, json, os, re
R = 'host_data/results'
RUNS = ['idqn_p4_step', 'idqn_p4', 'idqn_p4_fail', 'idqn_p4_rh', 'idqn_p4_rhf', 'ac_local_p4', 'ac_central_p4',
        'ac_local_rhf', 'ac_central_rhf', 'ac_local_duel_rhf', 'ac_central_duel_rhf', 'E040s2/flow']
SHUF = {'shuffled': 'path', 'shuffled_path': 'path', 'shuffled_all': 'all'}
for run in RUNS:
    for f in sorted(glob.glob(f'{R}/{run}/*_seed?*.json')):
        b = os.path.basename(f)
        m = re.match(r'(.+)_seed(\d)(?:_(.+))?\.json$', b)
        prefix, s, tag = m.group(1), int(m.group(2)), m.group(3) or ''
        d = json.load(open(f))
        keys = list(d['eval'])
        fails = sorted({int(re.match(r'fail(\d+)', k).group(1)) for k in keys})
        stales = sorted({int(k.split('_stale')[1]) if '_stale' in k else 0 for k in keys})
        a = [f"--config {d['config']}", f'--seed {s}', f"--eval-failures {','.join(map(str, fails))}",
             f"--eval-stale {','.join(map(str, stales))}"]
        if d.get('learner') == 'ac':
            a += ['--learner ac', f"--critic {d['critic']}"] + (['--duelling'] if '_duel' in prefix else [])
        if d.get('credit') == 'step':
            a += ['--credit step']
        sh = next((v for k, v in SHUF.items() if tag.endswith(k)), None)
        if sh:
            a += [f'--eval-shuffle {sh}']
        if run == 'E040s2/flow' and tag == '':
            a += ['--eval-rules random+flow,greedy']          # P3: same-pipeline ECMP/greedy
        ckpt = f'qnet_seed{s}.pt' if prefix == 'idqn' else f'{prefix}_seed{s}.pt'
        a += [f"--eval-tag {tag or 'base'}"]
        print(run, s, ckpt, b, ' '.join(a))
