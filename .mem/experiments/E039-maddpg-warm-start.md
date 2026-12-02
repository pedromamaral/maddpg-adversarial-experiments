# E039 — Table warm start with MADDPG LC (A049, D27)
Status: RUN 1 VOID (validity gate), fix @5d93837 2026-11-15, rerun pending. First impl was @b347dcf (src/idqn_control.py --warm-table now also for --learner ac; tools/run_E039.sh), not deployed. Avenue A049. Replicates E030 (K23) on the second learner.

Hypothesis H1: own-flow credit undoes the system-optimal Deltacom table for MADDPG LC too: a warm-started learner falls from ~86 to ~80 (ECMP), while the SP-86 control keeps ~97.
 H0: MADDPG LC holds the table (>=86) -> K23 is DQN-specific; C1/C4 wording scoped to DQN.
Change: warm start for the actor-critic learner (src/idqn_control.py, AC path): during --sp-pretrain behaviour = --warm-table, and a hinge on the actor scores (margin --warm-margin) makes the table path the argmax per (agent, dest); critic trains on the table behaviour as usual. Reuse --track-every (PDR + table_agree). No change for DQN or for runs without --warm-table.
Arms: dcW_lc (Deltacom 8x warm, flat exploration as E030 dcW), spW_lc (SP-86 3x warm, control). Cold reference: E021 dc_ac_local_fix (LC 80.2); check at implement that its protocol matches (fixed hotspot, n=0 training, same eval); if not, add a dcC_lc arm.
Config: flow credit, critic local, train n=0, fixed hotspot, 750 eps incl. 50 warm, track every 100, final eval n=0/4/8 20 paired eps, 3 seeds. Table files: data/results/E026_{dc,sp}/table_best.json.
Validity gate: at warm end agree ~1.00 and PDR ~86 (Deltacom) / ~97 (SP-86). Otherwise void, fix the hinge.
Reading (spread ~0.6-2 pp): dcW_lc final n=0 <=82 and spW_lc ~97 -> H1, K23 generalises. >=86 -> H0. 82-86 -> inconclusive.
Cost: ~60 lines; 2 arms x 3 seeds x ~6 h CPU; can share the server with E036/E037 tails.

## Implementation (2026-11-12, b347dcf)
- ActorCritic.update(warm=, warm_margin=): hinge relu(p_other - p_table + margin) on actor block-softmax probs, added to actor loss during --sp-pretrain; critic unchanged. Behaviour = table via existing sp_only path. DQN path untouched.
- Cold ref: E021 dc_ac_local_fix has the same protocol (flow, local critic, fixed hotspot, n=0, 750 eps, eps 1->0.05, 8x), so no dcC_lc arm.
- Smoke (local, 8 eps, 6 warm, SP-86): runs; track agree 0.31 after only ~300 updates, not a result. Synthetic check: hinge alone gives agree 1.0 after 300 steps. Real gate is the warm-end track in the first deploy; if agree < ~0.95 raise --warm-margin or drop the critic term in warm.
- Launcher: 6 chains (2 arms x 3 seeds), flat eps 0.05, --cpus 2 each.

## Run 1 (b347dcf, dd10c82 on server, 11-14 -> 11-15 06:28): VOID, validity gate not met
Warm end (ep49) table agree: dcW 0.69/0.66/0.67, spW 0.51/0.54/0.50 (PDR near the table: 85.8-86.1 dc, 96.3-96.6 sp). Per agent: 7/14 (dc) and 4/14 (sp) agents at 1.00, the rest 0.14-0.62, same agents in all 3 seeds.
Cause (inferred from code, not instrumented): MADDPG agents have per-agent replay buffers and update only when len(buf) >= batch (512); low-traffic PEs never reach it in 50 warm episodes, so their actors got no hinge. The DQN (E030) shares one buffer. First guess (critic term competing with hinge) was wrong: agents that updated sat at exactly 1.00.
Provisional, NOT to be quoted (gate failed): final n=0 dcW 80.55/79.93/80.43, spW 97.25/97.36/97.24; track ep699 agree 0.34-0.45. Run took ~14 h (not 6).
## Fix (@5d93837)
ActorCritic.warm_update: hinge-only actor step from observations alone, for every agent each update round during warm start, from a per-agent observation deque filled every step (no reward needed); hinge in update() kept. Smoke (local, SP-86, 6 warm eps, 1 seed): warm-end agree 1.00 for all 14 agents, PDR 95.3 (1-ep track). Rerun: tools/run_E039.sh unchanged, run 1 JSONs moved to host_data/results/E039_run1_void (server and local, 11-15), so E039 is clean for the rerun.
## Run 2 results (@c6e2ef7, 11-15 -> 11-16 07:56; fetched 12-01, .mem/results/E039.json; TRACK from ~/idqn/maddpg-E039-*.log)
Validity gate (ep49): PASS all 6. agree 1.0, PDR 86.28 (dcW x3), 97.24 (spW x3).
| arm | final n=0 (seeds) | n=4 | n=8 | ref |
|---|---|---|---|---|
| dcW_lc | 80.35 (79.68-80.70) | 72.65 (72.06-72.96) | ~65.5 (65.32-65.66) | cold flow LC E021 80.2 / 72.84 / 65.53; ECMP 80.4 |
| spW_lc | ~97.2 (96.98-97.42) | ~91.6 (91.28-91.95) | ~83.8 (83.44-84.07) | table 97.24 |
Track (PDR / agree): dcW ep99 78.1/0.75, 76.8/0.81, 81.9/0.79; ep299 78.5-79.4 / 0.48-0.57; ep699 78.9-79.0 / 0.34-0.41. spW ep99-199 dips to 94.5-97.0, back to 97.1-97.9 from ep299; agree ep699 0.40-0.42.
## Interpretation
- Rule applicable: yes (gate met; warm start is exactly on the table). Met substantively: dcW <= 82 in all 3 seeds by >= 1.3 pp (> spread 1.0); spW = table.
- Deltacom: MADDPG LC leaves the table within 50 own-flow episodes (86.3 -> 77-82 at ep99; s2 lags, 83.3 at ep199, 78.5 by ep299) and ends at the cold start / ECMP at all n. Same as the DQN (K23).
- SP-86 control: also leaves the table (agree 0.40-0.42, lower than the DQN's ~0.57) but keeps PDR: it rewrites to an equally good table. Agreement does not separate the two topologies; PDR does.
## Verdict
H1 supported: own-flow credit undoes the system-optimal Deltacom table for MADDPG LC as for DQN; K23 generalises across both learners (K23 revised).
