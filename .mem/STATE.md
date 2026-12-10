# STATE — 2026-12-10 (E041 done: H1 refuted, K28)

branch main @ 545aaf5 (T4 part 1 pushed); P4 committed+pushed; LaTeX build files untracked.
phase 12-09b: P4 done: C1 rescoped in paper1_v2 (title/abstract/intro contrib+positioning/sec:credit + tab:geant/discussion 2 clauses/conclusion+future work); tools/paper1_tables.py new T11g_geant2012 block (NUM geant2012_10x) from E040s2; pushed. Earlier 12-09: fetch + analyze E040 s2 + ideate -> D34 (P4 rescope C1, P3 in D32 re-eval, then P1 = E041). Previous: T4 part 1 (12-02). History: STATE-archive.md.
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; rebuild E040.json by hand.

## What changed (12-02)
- paper1_tables.py: GNN rows out of T6/T7 (D25); new TA_ci.tex (52 deltas, 8 intervals include 0, NOT interpreted). idqn_control.py saves per-episode pdr_series (D32, not smoke-tested). E033 +1.00 is 3/3 seeds; K21 note corrected; A051 proposed (default: limitation)

## Latest results (interpretation in K#/cards)
E041r1 (K28, 12-10): H1 REFUTED. SNR_step Geant/SP-86 0.88 [0.61, 1.27]: step-signal strength per live decision does not explain K05 vs K27. First run invalid (legacy reward). C1 wording unchanged, no mechanism sentence.
E040 s2 (K27, 12-09): H1 REFUTED / H0 on credit. Geant2012 10x: step 87.98, flow 88.91, ECMP 84.53, greedy 87.67; flow-step +0.94 within noise; both credits learn; static (shuffle -0.3). C1 credit effect stays SP-86 only. K26: alignment not a credit-effect predictor.
E039 (K23, high): MADDPG LC also undoes the Deltacom table (86.3 -> 80.35 = ECMP), SP-86 keeps 97.2.
E038 (K24, D30): in-range lies still steer. E037 (K10): no credit effect on Deltacom; C1 scoped to SP-86.
E036 (K25): searched tables below ECMP on shifts; headroom = training demand only. E035 (D26): gate A042 PASS.
E034 (K21): failure reaction shared by DQN and MADDPG LC/CC rhf on SP-86, runs via path_util. D25: no GNN in Paper 1.

## Active runs
none. D32re finished 12-10 06:42 UTC ('D32 all done'); NOT fetched or checked.

## Open problem
Deltacom missed headroom is credit, not search (K23); one-matrix TE (K25); demand-robust table not run (limitation).
K21: load vs path-set change inside path_util open (A051, default limitation).

## Task list to publish (D23)
Paper 1: T1-T3 done · T4 part 1 done (12-02), rest in paper.md 'To do' · E040 stage 2 analyse by 12-15 · T5 draft results/discussion, fix F1-F5 · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 after Paper 1 submission.

## Open for Pedro
- Untrack .mem/results/E041.json (force-added by mistake in 5bc0e55; results/ is gitignored, file stays on disk): `git rm --cached .mem/results/E041.json && git commit -m 'untrack E041 record'` (hook blocks it as text).
- E041 verdict: accept (H1 refuted, H0 strictly inconclusive)? Then log eval case. Paper: drop the '% D34: mechanism sentence' comment at paper1_v2.tex:461 (no mechanism found).
- after D32re check: promote mirror files over originals in host_data/results/<run>/ or point paper1_tables.py at D32/?

## EXACT next step
1. Fetch D32re: rsync host_data/results/D32 (infra.md, JSON only), python3 tools/d32_check.py (max|d| vs originals ~0, series present). P3 numbers -> research-think analyze (K27 caveat).
2. After Pedro accepts the E041 verdict: append eval-cases.md line.
3. T4 part 2 (incl. T11_deltacom: then fill Deltacom numbers in sec:credit, '% T5' comment) (no runs): T9-T13, F4, F5 (E039 row in T12/F5), T7 + E018.

## Read next
paper.md ('To do'), experiments/E040-credit-second-topology.md (Stage 2 prediction), decisions.md D31-D32.
