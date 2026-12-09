# E040 — Credit effect on a second public topology (A043 retargeted, D29)
Status: DONE, analysed 2026-12-09: H1 refuted, H0 on the credit contrast (no credit effect on Geant2012; both credits learn). Stage 2 deployed 2026-12-01 23:35 UTC (@9c7e74d, tools/run_E040s2.sh, configs/v2_zoo_geant2012_10x_s{0,1,2}.json); hard stop 2026-12-15. Earlier: stage 1 DONE 2026-11-12 18:53 (@dd10c82), analysed 2026-11-15: no go at the gridded loads; stage 1b (finer loads) proposed, stage 2 not started. Avenue A043. Staged: stage 2 only on a go from stage 1.

Hypothesis H1: per-decision flow credit beats step credit and ECMP wherever own-flow gain is aligned with system gain (as SP-86, K12, K18), so the SP-86 credit effect (K05) reappears on a public topology selected for alignment.
 H0: on an aligned topology with headroom flow credit still ~ step ~ ECMP -> C1's credit effect is an SP-86 fact; title and abstract scoped to it.
Stage 1 (screen, rules only, no training): 3-4 Topology Zoo graphs via tools/zoo_to_sp.py (choice at implement: public, PE/agent count and K-path diversity comparable to SP-86 / Deltacom). Per graph: calibrate load so ECMP PDR is in the 80-92 band (as 3x SP-86, 8x Deltacom); then (a) ECMP, greedy, greedy_stale2, SP at n=0 (tools/run_eval.sh, 20 paired eps); (b) own-flow effect and own vs system gain (tools/own_flow_effect.py, K12 method). Deltacom and SP-86 rows = the calibration of the predictor (own/system 0.42 and >=1).
 Go: at least one graph with greedy - ECMP >= 3 pp AND own gain >= system gain. Prediction written in this card BEFORE stage 2: aligned -> learns; a misaligned graph (if one has headroom) -> ~ECMP.
 No-go: no graph passes -> stop; the screen table goes to the paper as scope evidence (how common the aligned regime is); C1 stays scoped to SP-86.
Stage 2 (train, on the go graph): step MADDPG-LC vs flow MADDPG-LC (and flow DQN if cores allow), fixed hotspot, n=0 training, 750 eps, 3 seeds, eval n=0/4/8 20 paired eps + whole-obs shuffle at n=0. Same pipelines as E037 (step) and E021 (flow).
Reading (seed noise <=1.3 pp, unknown on the new graph: take the 3-seed spread): flow - step and flow - ECMP both > max(1.3 pp, 2x seed spread) -> H1, C1 holds on two topologies and the alignment predictor is confirmed once. Both within noise -> H0. One of the two -> report as is, no widening of C1.
Risks: own_flow_effect is medium confidence (K12; own_flow/ results are server-only, rsync them); alignment measured under ECMP background, not under the learned policy; one confirmed prediction is not a law; load calibration is a free parameter (fix the ECMP band before looking at greedy).
Cost: stage 1 ~2-3 days CPU (estimate, mostly conversion + calibration); stage 2 6-9 runs x ~6 h, 2 cpus each. Deadline 2027-01-14: stage 1 decision by ~11-20, else drop.

## Stage 1 implementation (2026-11-12, 90018a9)
- Graphs (chosen at implement, size/degree near Deltacom 113/2.85): Interoute 110/146, GtsCe 149/193, TataNld 145/186, Geant2012 40/61 (mesh, deg 3.05). Source: GitHub mirror sk2/topologyzoo (topology-zoo.org unreachable); graphml in host_data/topo_check/zoo_E040 (gitignored). Topologies configs/topologies/<g>_sp.txt via tools/zoo_to_sp.py; configs configs/v2_zoo_<g>.json = v2_deltacom.json (ttl 50, same hotspot) with the topology swapped.
- tools/own_flow_effect.py --load (override; default unchanged). One run per (graph, load) gives ECMP, greedy, own gain, system gain, own share.
- tools/run_E040.sh: loads 3 5 8 12 16 24 per graph (one chain each, 1.5 cpus) + calibration chain sp86_L3, deltacom_L8 (same code, replaces the server-only own_flow/). Out host_data/results/E040/<g>_L<load>.json; markers ~/idqn/run_E040.done (5 lines + 'all done').
- tools/e040_screen.py: load = ECMP in [80,92] closest to 86 (ECMP only); GO = greedy-ECMP >= 3 AND own_share >= 1. Not checked: greedy_stale2 / SP rows (add with run_eval.sh at the chosen load if needed).
- Smoke (local, Geant2012 5x, 1 ep): runs; ECMP 98.25 (out of band, hence loads up to 24x).

## Stage 1 results (2026-11-15; tools/e040_screen.py; 20 paired eps; own = own-flow gain over contested flows, share = own / system gain)
| graph | load (rule) | ECMP | greedy | greedy-ECMP | own | share | verdict |
|---|---|---|---|---|---|---|---|
| SP-86 (calib) | 3 | 91.42 | 95.69 | 4.28 | 5.91 | 1.38 | reference: learns |
| Deltacom (calib) | 8 | 80.40 | 84.89 | 4.49 | 1.87 | 0.42 | reference: ~ECMP |
| Interoute | 5 | 88.66 | 91.99 | 3.33 | 1.99 | 0.60 | no-go (misaligned) |
| Geant2012 | 8 | 91.92 | 93.70 | 1.78 | 4.83 | 2.71 | no-go (headroom < 3) |
| TataNld | 5 | 91.39 | 92.76 | 1.36 | 3.86 | 2.84 | no-go (headroom < 3) |
| GtsCe | 5 | 88.88 | 89.28 | 0.40 | 1.10 | 2.75 | no-go (no headroom at any load: <= 1.1 pp) |
Neighbouring loads (ECMP / gain / share): Geant2012 12x 76.5 / 3.90 / 2.97; TataNld 8x 74.1 / 3.94 / 3.69; Interoute 8x 71.8 / 6.40 / 0.96, 12x 56.2 / 6.98 / 1.59.
## Interpretation
- Calibration reproduces K12 with the same code (SP-86 own 5.91 vs system 4.28; Deltacom 1.87 vs 4.49): pipeline valid.
- By the pre-registered rule no graph is a go. But the grid was too coarse for the rule: it asks for the load with ECMP closest to 86, and Geant2012 and TataNld have only one in-band load, at the band's upper edge (91.4-91.9), with the next grid load already below 80. Their headroom grows fast in between (1.8 -> 3.9, 1.4 -> 3.9). The rule's operating point was not measured for these two.
- The share is strongly load-dependent (Interoute 0.53 -> 3.95 from 3x to 24x), so 'alignment' is a property of (topology, load), not of the topology; and share > 1 by up to 7.8x shows own and system gain are not on one scale (own is per contested flow). The predictor rests on two calibration points: medium-low confidence.
- Interoute is a second Deltacom-like point in band (headroom 3.3, share 0.60). GtsCe has no headroom at any load.
## Verdict (stage 1)
Inconclusive for the go/no-go: no go at the gridded loads; the rule's target load (ECMP ~86) is unmeasured for Geant2012 and TataNld. H1/H0 untested (no training).
Proposed stage 1b (same rule, no change of criteria): Geant2012 at 9, 10, 11x and TataNld at 6, 7x (5 runs, ~1 h each); pick ECMP closest to 86; GO if greedy-ECMP >= 3 and share >= 1. Then stop or stage 2 as in the card. Decision by ~11-20 unchanged.
## Stage 1b results (fetched 2026-12-01; tools/e040_screen.py, raw in host_data/results/E040, .mem/results/E040{,_screen}.json)
| graph | load | ECMP | greedy | greedy-ECMP | own | share | screen rule |
|---|---|---|---|---|---|---|---|
| Geant2012 | 9 | 88.33 | 90.99 | 2.65 | 6.91 | 2.60 | |
| Geant2012 | **10** (ECMP closest to 86) | 84.53 | 87.67 | 3.14 | 9.23 | 2.94 | **GO** |
| Geant2012 | 11 | 80.66 | 84.07 | 3.42 | 9.79 | 2.87 | |
| TataNld | **6** (ECMP closest to 86) | 86.31 | 88.81 | 2.49 | 7.18 | 2.88 | no-go (headroom < 3) |
| TataNld | 7 | 80.34 | 83.63 | 3.29 | 10.53 | 3.20 | |
Not interpreted yet (research-think analyze E040). Per card: GO -> write the stage 2 prediction here before any training.
## Interpretation (stage 1b, 2026-12-01)
- Rule applicable: yes. The rule's load (ECMP closest to 86) is now measured: Geant2012 10x (84.53), TataNld 6x (86.31). Criteria unchanged from the card.
- Geant2012 10x: alignment met by a wide margin (share 2.94, own 9.23 vs system 3.14). Headroom met only nominally: 3.14 vs 3.00, a 0.14 pp margin; own_flow_effect.py gives no SE for the paired system gain (own-flow SE is 0.5-0.7, K12), so the margin is very likely inside noise. Supporting: the next in-band load (11x, ECMP 80.66) gives 3.42; 9x gives 2.65. Headroom at the operating point is ~3 pp, not clearly above it.
- Second look: 1b re-screened the 2 graphs whose stage 1 headroom was rising, which raises the chance of a nominal pass. Load still chosen by ECMP only, so no selection on greedy.
- TataNld 6x: no-go (2.49, 0.5 below the bar; 7x passes at 3.29 but has ECMP 80.34, not the rule's load).
- Calibration context: Geant2012 10x headroom (3.14) is below SP-86 (4.28) and Deltacom (4.49); the alignment (2.94) is above SP-86 (1.38).
## Verdict (stage 1b)
GO by the pre-registered rule, marginal: alignment clearly met, headroom at the threshold (3.14 vs 3, inside likely noise). Not a pass by a margin. Stage 2 power risk: with ~3 pp of rules headroom, flow - ECMP > 1.3 needs the learner to capture >40% of the greedy gain (on SP-86 flow exceeded greedy: 97.3 vs 95.7; step was ECMP+1.3: 92.7 vs 91.4). TataNld out.
Deadline note: the card's decision date (~11-20) has passed (1b finished 11-16, fetched 12-01). Running stage 2 is Pedro's call (D#).
## Stage 2 prediction (written 2026-12-01, BEFORE any stage 2 code or run)
Setting: Geant2012 10x, fixed hotspot, n=0 training, 750 eps, 3 seeds, eval 20 paired eps; ECMP 84.53, greedy 87.67 (rules, this screen).
H1 predicts: flow MADDPG-LC n=0 >= 86.5 (ECMP + 2) in all 3 seeds, flow - step > max(1.3, 2x seed spread), step within ECMP +- 1.5.
H0 (C1's credit effect is SP-86-specific): flow - ECMP <= 1.3 or flow - step <= max(1.3, 2x spread).
Mixed per card: only one of the two differences clears the bar -> report as is, no widening of C1.
## Stage 2 plan (D31, 2026-12-01)
Arms: step MADDPG-LC (E037 pipeline) and flow MADDPG-LC (E021 pipeline) on configs/v2_zoo_geant2012.json at 10x, fixed hotspot, n=0 train, 750 eps, seeds 0-2; eval n=0/4/8 20 paired eps (policy/ECMP/greedy) + whole-obs shuffle at n=0. Plus own_flow_effect.py --load 10 on Geant2012 with 2 extra seeds (headroom SE). Reading and prediction: as written above, unchanged.
contract:
  budget: {cpu_runs: 6 training (2 cpus each) + 2 screen seeds, max_relaunches: 2, max_sessions: 4}
  may_do_alone: [implement launcher/config behind flags (no change to step/flow pipelines), smoke test, git push + git pull deploy on server, status, fetch, summarize, analyze against the fixed prediction]
  must_ask: [reward/credit/metric definition change, baseline change, any edit of the prediction or reading rule, extra arms (e.g. DQN), docker rm/stop, any host other than server, paper/ edits]
  stop_when: [verdict written, 2026-12-15 reached without analysis (-> drop, scope C1 to SP-86), 2 relaunches failed, NaN/OOM twice]
  on_stop: write verdict + "Open for Pedro" in STATE.md; never start the next E### without a D#
## Stage 2 implementation (2026-12-01, @9c7e74d)
Launcher tools/run_E040s2.sh; configs v2_zoo_geant2012_10x_s{0,1,2}.json = v2_zoo_geant2012.json with training + attack_eval load 10x and training.seed s (nothing else). own_flow_effect.py gained --seed (default 20240601 = original); screen seeds 1, 2.
Step arm: E037 pipeline -> host_data/results/E040s2_step_s<s>/E040s2_eval/n_{0,4,8}. Flow arm: E021 flags (--batch 256 --updates 20) -> host_data/results/E040s2/flow/ac_local_seed<s>.json (+ _shuffled_all.json, n=0).
Deviation to note: whole-obs shuffle exists only in idqn_control, so it is run on the flow arm only (the step pipeline has no shuffle; E037 had none either).
Smoke (server container, 2 eps / 1 epoch): all four commands ran and wrote outputs; run_eval.sh not smoke-tested (unchanged E037 path, LOAD=10).
## Stage 2 fetched (2026-12-09)
All 20 files (3x step train+eval n0/4/8, 6 flow, 2 screen) in host_data/results/E040s2*; metrics keyed s2/* in .mem/results/E040.json (rebuilt by hand; backup of pre-fetch record not kept in repo). Step eval: 'policy'/'random+flow' (=ECMP)/'greedy' per n; flow eval has learner pdr only (baselines from step eval, same config/load). Eval finished inside each step job (no separate eval lag). Not interpreted: research-think analyze E040.
## Stage 2 results (Geant2012 10x, n=0 train, 3 seeds, 20 paired eval eps; .mem/results/E040.json s2/*)
| n | step (spread) | flow (spread) | ECMP | greedy | flow-step (per seed) | flow-ECMP | step-ECMP |
|---|---|---|---|---|---|---|---|
| 0 | 87.98 (1.14) | 88.91 (0.33) | 84.53 | 87.67 | +0.94 (+0.69/+1.50/+0.62) | +4.38 | +3.45 |
| 4 | 75.08 (1.83) | 75.13 (0.34) | 74.55 | 78.97 | +0.05 (+0.90/-1.27/+0.53) | +0.58 | +0.53 |
| 8 | 67.65 (1.22) | 68.91 (0.52) | 66.92 | 70.73 | +1.26 (+1.57/+0.37/+1.85) | +1.99 | +0.73 |
Flow whole-obs shuffle n=0: -0.29/-0.30/-0.40 (static table). Flow least-loaded 0.53-0.55 vs chance 0.44-0.45. Headroom screen seeds: 3.14 / 3.05 / 2.64 (mean 2.94, below the 3 pp bar on average).
## Interpretation (stage 2, 2026-12-09)
- Rule applicable: yes (GO graph and load, 3 seeds, n=0 training, n=0/4/8 eval, as pre-registered). Precondition shaky: headroom ~2.9 pp on 3 screen seeds; both learners beat rules-greedy anyway, so the headroom did not cap them.
- Credit contrast: flow-step +0.94 < bar max(1.3, 2x1.14=2.28) and < REF seed noise 1.3; 1/3 seeds >1.3, only nominally. No credit effect. H1's 'step within ECMP +-1.5' fails: step learns too (+3.45, above greedy).
- Learnability: both credits beat ECMP by far (+4.4 flow, +3.5 step), so this aligned graph is learnable regardless of credit; what is learned is static (shuffle -0.3).
- Caveat (reviewer): flow PDR is from idqn_control's eval, step/ECMP/greedy from run_eval, not paired; a pipeline offset of ~0.5-1 pp could create or hide the flow-step gap. Missing cell: ECMP/greedy evaluated in idqn_control on the flow arm's episodes (eval-only, cheap). flow-ECMP and step-ECMP are far outside that.
- Under failures (n=0 training) both near ECMP, far below greedy: expected.
## Verdict (stage 2)
H1 REFUTED; H0 on the credit contrast (H0's 'or' clause met: flow-step <= max(1.3, 2x spread)). The card's Reading would call it 'one of the two' (flow-ECMP clears, flow-step not) -> report as is; same consequence: C1 not widened, credit effect shown on SP-86 only. Alignment (K12/K26) did not predict a credit effect; it may predict learnability (post hoc, not a claim). Reviewer changed the label from MIXED to H0 (flow-ECMP is not a credit contrast).

