# STATE — 2026-12-02

12-02 session: research-do status only (tools/runs_status.sh). E040s2 3/8 done at 02:00 UTC (flow s0,s1,s2); step s0-2, shufall, screen sd1/sd2, eval still running (load 9.6, GPU 90%). runs_status.sh prints "no container" for E040s2 jobs (name pattern mismatch; ignore). No fetch, no code or result changes. Hook flagged .mem/strategy.md as changed; not by me this session (pre-existing uncommitted edit).
12-02 T4 session (research-do figures): GNN rows out of T6/T7 (tex T7 tabular fixed; T1 v1 GNN rows kept -> Open for Pedro); E033 +1.00 is 3/3 seeds; k-paths ARE recomputed after failure (K21 note corrected: no 0.0 dead path); new TA_ci.tex (52 headline deltas, 8 intervals incl. 0, seed-range stopgap, NOT interpreted); D32: idqn_control.py now saves per-episode pdr_series (not smoke-tested; additive) -> eval-only re-run of paper learner ckpts (all 11 runs x 3 ckpts present on server, E018=idqn_p4_fail, E028 under E028/ and E032/) after E040s2. paper.md condensed (resolved branches -> paper-archive.md).
12-02 earlier (Opus): code read on failure observation -> K21 note appended (no failure flag; reaction runs via path_util) and A051 proposed (per-group shuffle ~1 day; load-vs-failure split ~2 days). Default: limitation in paper, run A051(a) only if Pedro asks. Open problem "failure flag or load reading" now = A051. Effort estimate for demand-robust Deltacom table: ~2-3 days (code + search), default: limitation (K25).

branch main @ 9c7e74d (E040 stage 2 launcher pushed); .mem/ edits of 12-01 sessions NOT committed (plus pre-existing uncommitted harness files: .claude/*, CLAUDE.md, .gitignore, .mem/experiments/_TEMPLATE.md).
phase this session: research-do implement + deploy E040 stage 2 (done). Earlier 12-01: fetch + analyze E040 1b, E039 (D31).
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; E040.json was rebuilt 12-01 from raw files.

## What changed (12-01)
- fetched host_data/results/E040 (31 JSONs incl. stage 1b) and E039 (6 JSONs); .mem/results/E039.json, E040.json (rebuilt), E040_screen.json
- runs.md: E040b, E039 -> done/fetched; E040 card: stage 1b table appended (not interpreted)

## Latest results (interpretation in K#/cards)
E040 1b (K26 revised): GO by rule on Geant2012 10x, MARGINAL (headroom 3.14 vs bar 3, no SE; share 2.94); TataNld no-go. Stage 2 agreed (D31), prediction in card, stop 12-15.
E039 (K23 revised, high): H1 supported; MADDPG LC also undoes the Deltacom table (86.3 -> 80.35 = cold/ECMP), SP-86 control keeps 97.2. A049 done.
E038 (K24 revised, D30): H1 refuted, in-range lies still steer. E037 (K10 revised): no credit effect on Deltacom; C1 scoped to SP-86.
E036 (K25): searched tables 4-10 pp below ECMP on shifts; Deltacom headroom = training demand only; C4 scoped.
E035 (K24, D26): gate A042 PASS; Paper 2 after Paper 1 submission.
E030 (K23): Deltacom warm start on E026 table falls 86.3 -> ~80 (= ECMP); credit undoes the optimum.
E034 (K21 revised): failure reaction shared by DQN and MADDPG LC/CC rhf on SP-86. D25: GNN dropped from Paper 1 (A046 parked).

## Active runs
E040s2 on server (8 containers, all 16 cores), started 12-01 23:35 UTC, ETA ~6-14 h; ~/idqn/run_E040s2.done (8 lines + all done). Row in runs.md.

## Open problem
Deltacom's missed headroom is credit, not search (K23); one-matrix TE (K25). Open: demand-robust static table vs ECMP on Deltacom (not run).
K21 reaction shared across learners; failure flag or load reading: open. Unchecked: per-seed signs of E033 +1.00 (T4).

## Task list to publish (D23)
Paper 1: T1-T3 done · E038, E039 analysed; E040 stage 1b analysed (GO, marginal), stage 2 to implement (D31) · T4 paper1_tables.py (remove GNN rows D25, A050 paired-bootstrap CIs) · T5 draft results/discussion, fix F1-F4 · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 lit check + scope after Paper 1 submission.

## EXACT next step
1. research-do status (from 12-02 ~14:00 UTC): when run_E040s2.done says all done -> research-do fetch E040 (E040s2_step_s*/E040s2_eval, E040s2/flow, E040s2/screen_L10_sd*; summarize_run.py does NOT read own_flow JSONs, rebuild by hand) -> research-think analyze E040 stage 2 against the fixed prediction. Hard stop 2026-12-15.
2. After E040s2 frees the server: research-do implement D32 re-eval (launcher: eval-only, every learner cell the tables read: fail0-8, stale2, shiftA/B, _shuffled/_shuffled_all; keep file names so paper1_tables.py picks pdr_series up; deploy via git pull, not before E040s2 ends) -> TA_ci switches to 'episode' automatically.
3. T4 continues (no runs): T9-T13, F4, F5 (E039 row in T12/F5), extend T7 with E018. List in paper.md 'To do'.

## Open for Pedro
- T1_v1 still has 3 v1 GNN rows (CC-Simple-GNN etc.): keep as v1 evidence, or drop per D25?

## Read next
experiments/E040-credit-second-topology.md (Stage 2 prediction + implementation; shuffle is flow-arm only), conclusions.md K23/K26, decisions.md D29.
