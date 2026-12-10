# STATE — 2026-12-10 (D32re fetched: 36/591 cells not reproduced, cause = neighbour order; do not promote yet)

branch main @ 545aaf5 (T4 part 1 pushed); P4 committed+pushed; LaTeX build files untracked.
phase 12-09b: P4 done: C1 rescoped in paper1_v2 (title/abstract/intro contrib+positioning/sec:credit + tab:geant/discussion 2 clauses/conclusion+future work); tools/paper1_tables.py new T11g_geant2012 block (NUM geant2012_10x) from E040s2; pushed. Earlier 12-09: fetch + analyze E040 s2 + ideate -> D34 (P4 rescope C1, P3 in D32 re-eval, then P1 = E041). Previous: T4 part 1 (12-02). History: STATE-archive.md.
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; rebuild E040.json by hand.

## What changed (12-02)
- paper1_tables.py: GNN rows out of T6/T7 (D25); new TA_ci.tex (52 deltas, 8 intervals include 0, NOT interpreted). idqn_control.py saves per-episode pdr_series (D32, not smoke-tested). E033 +1.00 is 3/3 seeds; K21 note corrected; A051 proposed (default: limitation)

## D32re check (12-10): complete, NOT promotable as is
- 156/156 files, 591 cells, all with 20-episode series, 0 missing. 555 exact; 36 differ: ONLY base fail0/fail2 of the 6 failure-trained runs (idqn_p4_rhf, idqn_p4_fail, ac_{local,central}{,_duel}_rhf). |d| <= 0.32 except idqn_p4_rhf s2 fail0 96.26 -> 94.99 (-1.27).
- Cause (code + local topology check; reproducing run NOT done): restore_intact() (network_environment.py:374) re-adds links in another order, so get_neighbors() order, i.e. the adjacent-link obs slots (get_state :744), changes after the first failure, for all 14 SP-86 agents (k-paths unchanged). Deltacom: 10/14 agents, and 14 agent k-path sets too.
- Originals' base eval ran after failure training (rebuilt order); fresh eval-only starts in the build order until the first restore. So: D32 base fail0 (and fail2 ep 1) use an order these nets rarely saw in training; the originals' --eval-only n=0 cells (shift*, shuffled*) already have the same issue, base does not.
- Unquantified: nets trained WITHOUT failures meet the rebuilt order at n>=2 (may inflate their failure loss: touches K21/K22 contrasts); Deltacom tables/learners under failures.
- P3 (Geant2012 10x flow, same episodes, n=0/4/8): flow 88.91/75.13/68.91, ECMP 84.53/74.55/66.92, greedy 87.67/78.97/70.73. n=0 equals K27's numbers.

## Latest results (interpretation in K#/cards)
E041r1 (K28, 12-10): H1 REFUTED. SNR_step Geant/SP-86 0.88 [0.61, 1.27]: step-signal strength per live decision does not explain K05 vs K27. First run invalid (legacy reward). C1 wording unchanged, no mechanism sentence.
E040 s2 (K27, 12-09): H1 REFUTED / H0 on credit. Geant2012 10x: step 87.98, flow 88.91, ECMP 84.53, greedy 87.67; flow-step +0.94 within noise; both credits learn; static (shuffle -0.3). C1 credit effect stays SP-86 only. K26: alignment not a credit-effect predictor.
E039 (K23, high): MADDPG LC also undoes the Deltacom table (86.3 -> 80.35 = ECMP), SP-86 keeps 97.2.
E038 (K24, D30): in-range lies still steer. E037 (K10): no credit effect on Deltacom; C1 scoped to SP-86.
E036 (K25): searched tables below ECMP on shifts; headroom = training demand only. E035 (D26): gate A042 PASS.
E034 (K21): failure reaction shared by DQN and MADDPG LC/CC rhf on SP-86, runs via path_util. D25: no GNN in Paper 1.

## Active runs
D32proof: 18 jobs launched 12-10 16:44 UTC @7e1e453 (runs.md; done marker ~/idqn/run_D32proof.done).

## Open problem
Deltacom missed headroom is credit, not search (K23); one-matrix TE (K25); demand-robust table not run (limitation).
K21: load vs path-set change inside path_util open (A051, default limitation).

## Task list to publish (D23)
Paper 1: T1-T3 done · T4 part 1 done (12-02), rest in paper.md 'To do' · E040 stage 2 analyse by 12-15 · T5 draft results/discussion, fix F1-F5 · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 after Paper 1 submission.

## Open for Pedro
- Untrack .mem/results/E041.json (force-added by mistake in 5bc0e55; results/ is gitignored, file stays on disk): `git rm --cached .mem/results/E041.json && git commit -m 'untrack E041 record'` (hook blocks it as text).
- Paper: OK to drop the '% D34: mechanism sentence' comment at paper1_v2.tex:461? (E041 found no mechanism; verdict accepted 12-10)
- D32proof approved + launched 12-10. Only n=8,0,2 without stale: if it matches, take these fail0/fail2 cells and the D32 mirror for all others. Server disk 96% full (25 GB free; infra.md says 113).
- Then: fix restore_intact to keep one order (changes eval of nets already trained) or state as a limitation? Needs research-think.

## EXACT next step
1. When D32proof is done: rsync host_data/results/D32proof (JSON only), compare fail0/fail2/fail8 with originals (predict exact match). Then research-think analyze: neighbour-order effect on K21/K22 + Deltacom, and P3 vs the K27 caveat. Do not promote D32/ or point paper1_tables.py at it before.
2. T4 part 2 (incl. T11_deltacom: then fill Deltacom numbers in sec:credit, '% T5' comment) (no runs): T9-T13, F4, F5 (E039 row in T12/F5), T7 + E018.

## Read next
paper.md ('To do'), experiments/E040-credit-second-topology.md (Stage 2 prediction), decisions.md D31-D32.
