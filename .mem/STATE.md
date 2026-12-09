# STATE — 2026-12-09

branch main @ 545aaf5 (T4 part 1 pushed); working tree clean except LaTeX build files in paper/paper1_v2 (untracked).
phase this session (12-09): fetch + research-think analyze E040 stage 2 (done; verdict pending Pedro accept for eval-cases). Previous: T4 part 1 (12-02). History: STATE-archive.md.
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; rebuild E040.json by hand.

## What changed (12-02)
- paper1_tables.py: GNN rows out of T6/T7 (D25); new TA_ci.tex (52 deltas, 8 intervals include 0, NOT interpreted). idqn_control.py saves per-episode pdr_series (D32, not smoke-tested). E033 +1.00 is 3/3 seeds; K21 note corrected; A051 proposed (default: limitation)

## Latest results (interpretation in K#/cards)
E040 s2 (K27, 12-09): H1 REFUTED / H0 on credit. Geant2012 10x: step 87.98, flow 88.91, ECMP 84.53, greedy 87.67; flow-step +0.94 within noise; both credits learn; static (shuffle -0.3). C1 credit effect stays SP-86 only. K26: alignment not a credit-effect predictor.
E039 (K23, high): MADDPG LC also undoes the Deltacom table (86.3 -> 80.35 = ECMP), SP-86 keeps 97.2.
E038 (K24, D30): in-range lies still steer. E037 (K10): no credit effect on Deltacom; C1 scoped to SP-86.
E036 (K25): searched tables below ECMP on shifts; headroom = training demand only. E035 (D26): gate A042 PASS.
E034 (K21): failure reaction shared by DQN and MADDPG LC/CC rhf on SP-86, runs via path_util. D25: no GNN in Paper 1.

## Active runs
none. E040s2 all done 12-03 02:04 UTC; fetched 12-09 (20 files, host_data/results/E040s2*; metrics s2/* in .mem/results/E040.json, rebuilt by hand). Containers already gone; nothing to rm.

## Open problem
Deltacom missed headroom is credit, not search (K23); one-matrix TE (K25); demand-robust table not run (limitation).
K21: load vs path-set change inside path_util open (A051, default limitation).

## Task list to publish (D23)
Paper 1: T1-T3 done · T4 part 1 done (12-02), rest in paper.md 'To do' · E040 stage 2 analyse by 12-15 · T5 draft results/discussion, fix F1-F5 · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 after Paper 1 submission.

## Open for Pedro
- E040 verdict: accept 'H1 refuted / H0 on credit' (reviewer changed it from MIXED)? Then log eval case in .mem/eval-cases.md.
- Paper use (D#): report Geant2012 as a third graph (SP-86 flow-only learns, Deltacom none, Geant2012 both) in scope/limitations, or leave out? It weakens 'credit decides' as a general claim.
- Optional cheap check: ECMP/greedy evaluated in idqn_control on the flow arm's episodes (removes cross-pipeline caveat); could ride on the D32 re-eval launcher.

## EXACT next step
1. Pedro decides the 3 'Open for Pedro' items (write D34).
2. Then research-do implement D32 re-eval: eval-only launcher over every learner cell the tables read (fail0-8, stale2, shiftA/B, _shuffled, _shuffled_all), same file names; deploy via git pull (E040s2 ended; server free); TA_ci switches to 'episode' by itself.
3. T4 part 2 (no runs): T9-T13, F4, F5 (E039 row in T12/F5), T7 + E018.

## Read next
paper.md ('To do'), experiments/E040-credit-second-topology.md (Stage 2 prediction), decisions.md D31-D32.
