"""E041 compare: SNR_step / SNR_flow per graph and the pre-registered ratio SNR_step(Geant2012)/SNR_step(SP-86)
with a 95% episode-bootstrap interval (2000 draws, graphs resampled independently). Reads host_data/results/E041r1
(training reward; host_data/results/E041 is the invalid first run) or the directory given as argument."""
import json, os, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'host_data/results/E041r1'
G = ['sp86', 'deltacom', 'geant2012']


def eps(g):
    z = np.load(os.path.join(D, f'{g}.npz'))
    return [z[k] for k in sorted(z.files, key=lambda s: int(s.split('_')[1]))]


def snr(rows, col):
    x, ll = rows[:, col], rows[:, 0]
    return abs(x[ll == 1].mean() - x[ll == 0].mean()) / x.std()


E = {g: eps(g) for g in G if os.path.exists(os.path.join(D, f'{g}.npz'))}
for g in E:
    j = json.load(open(os.path.join(D, f'{g}.json')))
    print(f"{g:10s} A={j['agents']} live_k04={j['live_share_k04']:.4f} place={j['placement_share']:.4f} contested={j['contested_decisions']} "
          f"SNR_step={j['snr_step']:.4f} SNR_flow={j['snr_flow']:.4f} dilution={j['dilution_flow_over_step']}")
rng = np.random.default_rng(0)


def boot(g, col):
    e = E[g]
    return np.array([snr(np.concatenate([e[i] for i in rng.integers(0, len(e), len(e))]), col) for _ in range(2000)])


if 'sp86' in E and 'geant2012' in E:
    out = {}
    for name, col in (('step', 1), ('flow', 2)):
        a, b = boot('geant2012', col), boot('sp86', col)
        pt = snr(np.concatenate(E['geant2012']), col) / snr(np.concatenate(E['sp86']), col)
        lo, hi = np.percentile(a / b, [2.5, 97.5])
        out[name] = dict(ratio=round(float(pt), 3), ci95=[round(float(lo), 3), round(float(hi), 3)])
        print(f"SNR_{name}(Geant2012)/SNR_{name}(SP-86) = {pt:.3f}  95% [{lo:.3f}, {hi:.3f}]")
    json.dump(out, open(os.path.join(D, 'compare.json'), 'w'), indent=1)
