# STATE archive (history moved out of STATE.md; never read by default)

## 2026-12-01
- branch main @ 9c7e74d (E040 stage 2 launcher pushed). Sessions: fetch + analyze E040 1b, E039 (D31); implement + deploy E040 stage 2.
- fetched host_data/results/E040 (31 JSONs incl. stage 1b) and E039 (6 JSONs); .mem/results/E039.json, E040.json (rebuilt), E040_screen.json
- runs.md: E040b, E039 -> done/fetched; E040 card: stage 1b table appended (not interpreted)

## 2026-12-02 (status + Opus sessions)
- status: E040s2 3/8 done at 02:00 UTC (flow s0-2). runs_status.sh prints "no container" for E040s2 (name pattern mismatch).
- harness files + 12-01 .mem edits committed (abdc1fc); K21 note + A051 (271f971).
- effort estimates: A051(a) per-group shuffle ~1 day, (b) ~2 days; demand-robust Deltacom table ~2-3 days; default for both: limitation in paper.
- T4 session (545aaf5): GNN rows out of T6/T7; E033 +1.00 3/3 seeds; k-paths recomputed after failure; TA_ci.tex; D32 pdr_series save; paper.md condensed.

## D32re check (12-10): complete, NOT promotable as is
- 156/156 files, 591 cells, all with 20-episode series, 0 missing. 555 exact; 36 differ: ONLY base fail0/fail2 of the 6 failure-trained runs (idqn_p4_rhf, idqn_p4_fail, ac_{local,central}{,_duel}_rhf). |d| <= 0.32 except idqn_p4_rhf s2 fail0 96.26 -> 94.99 (-1.27).
- Cause (CONFIRMED by D32proof 12-10: n=8 first -> all 36 fail0/fail2 cells equal the originals; D32 fail2 differs in episode 1 only, 18/18): restore_intact() (network_environment.py:374) re-adds links in another order, so get_neighbors() order, i.e. the adjacent-link obs slots (get_state :744), changes after the first failure, for all 14 SP-86 agents (k-paths unchanged). Deltacom: 10/14 agents, and 14 agent k-path sets too.
- Originals' base eval ran after failure training (rebuilt order); fresh eval-only starts in the build order until the first restore. So: D32 base fail0 (and fail2 ep 1) use an order these nets rarely saw in training; the originals' --eval-only n=0 cells (shift*, shuffled*) already have the same issue, base does not.
- Resolved -> K29 (K29check): K21/K22/K23 unchanged, reordering costs no-failure nets <= 0.14 pp (learner means); E033 +1.00 -> +0.78.
- P3 (Geant2012 10x flow, same episodes, n=0/4/8): flow 88.91/75.13/68.91, ECMP 84.53/74.55/66.92, greedy 87.67/78.97/70.73. n=0 equals K27's numbers.
