# STATE — 2026-12-02

branch main @ 545aaf5 (T4 part 1 pushed); working tree clean except LaTeX build files in paper/paper1_v2 (untracked).
phase this session: research-do figures, T4 part 1 (done). History: STATE-archive.md.
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; rebuild E040.json by hand.

## What changed (12-02)
- paper1_tables.py: GNN rows out of T6/T7 (D25); new TA_ci.tex (52 deltas, 8 intervals include 0, NOT interpreted). idqn_control.py saves per-episode pdr_series (D32, not smoke-tested). E033 +1.00 is 3/3 seeds; K21 note corrected; A051 proposed (default: limitation)

## Latest results (interpretation in K#/cards)
E040 1b (K26 revised): GO on Geant2012 10x, MARGINAL (headroom 3.14 vs bar 3); TataNld no-go. Stage 2 running (D31), stop 12-15.
E039 (K23, high): MADDPG LC also undoes the Deltacom table (86.3 -> 80.35 = ECMP), SP-86 keeps 97.2.
E038 (K24, D30): in-range lies still steer. E037 (K10): no credit effect on Deltacom; C1 scoped to SP-86.
E036 (K25): searched tables below ECMP on shifts; headroom = training demand only. E035 (D26): gate A042 PASS.
E034 (K21): failure reaction shared by DQN and MADDPG LC/CC rhf on SP-86, runs via path_util. D25: no GNN in Paper 1.

## Active runs
E040s2 on server, started 12-01 23:35 UTC; 3/8 done (flow s0-2, 02:00); 3 step containers still TRAINING at 12-02 18:00 UTC (150 epochs, ~10 min/epoch, epoch 100 at 16:30) -> train ends ~01:00 UTC 12-03, eval 1-2 h, all done ~03:00 UTC 12-03 (runs.md ETA corrected). ~/idqn/run_E040s2.done (8 lines + all done).
Caution: tools/runs_status.sh prints "(no container)" for every run (name matching bug); use `docker ps` on server + the .done file.

## Open problem
Deltacom missed headroom is credit, not search (K23); one-matrix TE (K25); demand-robust table not run (limitation).
K21: load vs path-set change inside path_util open (A051, default limitation).

## Task list to publish (D23)
Paper 1: T1-T3 done · T4 part 1 done (12-02), rest in paper.md 'To do' · E040 stage 2 analyse by 12-15 · T5 draft results/discussion, fix F1-F5 · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 after Paper 1 submission.

## Open for Pedro
- none (D33: T1 v1 GNN rows kept; T5 adds one sentence in sec v1)

## EXACT next step
1. Fetch tried 12-02 18:00, not ready, nothing fetched; retry from ~03:00 UTC 12-03 when run_E040s2.done says all done: research-do fetch E040 (E040s2_step_s*/E040s2_eval, E040s2/flow, E040s2/screen_L10_sd*; rebuild JSON by hand) -> research-think analyze E040 stage 2 against the fixed prediction.
2. Then research-do implement D32 re-eval: eval-only launcher over every learner cell the tables read (fail0-8, stale2, shiftA/B, _shuffled, _shuffled_all), same file names; deploy via git pull only after E040s2 ends; TA_ci switches to 'episode' by itself.
3. T4 part 2 (no runs): T9-T13, F4, F5 (E039 row in T12/F5), T7 + E018.

## Read next
paper.md ('To do'), experiments/E040-credit-second-topology.md (Stage 2 prediction), decisions.md D31-D32.
