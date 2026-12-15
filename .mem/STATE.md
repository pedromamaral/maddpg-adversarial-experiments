# STATE — 2026-12-15 (strategy gate: WRITE; framing question open)

branch main @ dd451be (+ this STATE commit). LaTeX build files untracked. Paper builds locally (Routing.bib added 63b3017): 14 pp, 0 undefined.
phase 12-15c: research-think strategy -> WRITE, no new runs (gate table in strategy.md). Open: Pedro to choose title/headline emphasis (C1-led vs what-is-learned-led) before T5.
phase 12-15b: T4 part 2 in tools/paper1_tables.py (T9-T13, F4, F5; all match LEDGER); E037/E021 were already local, own_flow/ fetched. 12-15a: cleared 'Open for Pedro'. Previous: lit refresh WRITE (12-14), E042 MIXED (K30, 12-13). History: STATE-archive.md.
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; rebuild E040.json by hand.

## What changed (12-14/15)
- Paper: D34 comment dropped; A050 prose check passed (no claim rests on a zero-crossing CI); D36 link-order limitation sentence in Discussion (no number: T5 adds K29 magnitude via paper1_tables.py).
- tab:soa_overview +3 rows (Boltres PackeRL 2024, LOGGIA 2026; Filippini CNSM26, from PDF). Rios-Guiral COMST 2026 cited 3x (tex:86, credit-assignment gap, baselines); claims checked vs HAL copy.
- Routing.bib copied from DiogoRaimundo/paperfinal (only copy with all cited keys); check vs Overleaf copy if one is newer.
- D36: restore_intact unchanged for Paper 1; fix before any Paper 2 training.

## Latest results (interpretation in K#/cards)
E042 (K30): MIXED; live-only step reward A 93.20, C 92.56 vs flow 96.9/97.3; B diverged (FLAG).
E041r1 (K28): H1 REFUTED. E040 s2 (K27): both credits learn on Geant2012 10x; C1 credit effect SP-86 only.
K29: link order; K21-K23 unchanged, E033 +0.78. E039 (K23), E038 (K24), E037 (K10), E036 (K25), E035 (D26 PASS), E034 (K21). D25: no GNN in Paper 1.

## Active runs
None. D32proof: DO NOT use its fail8 cells.

## Open problem
Deltacom missed headroom is credit, not search (K23); one-matrix TE (K25); demand-robust table not run (limitation). K21 load vs path-set change open (A051, default limitation).

## Task list to publish (D23)
Paper 1: T1-T3 done · T4 part 1 done · E042 MIXED · lit refresh DONE (in paper 12-15) · T4 part 2 DONE 12-15 · T5 draft results/discussion, fix F1-F5 · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 after Paper 1 submission (first: fix restore_intact, D36).

## Open for Pedro
- Framing before T5: keep C1-led title or lead with C3/C4 ('what is learned'); see strategy.md gate 2026-12-15.
- Untrack .mem/results/E041.json (hook blocks Claude): `git rm --cached .mem/results/E041.json && git commit -m 'untrack E041 record'`
- Server disk 28 GB free (96%); ours ~5 GB host_data + 36 GB image; only lever is the shared docker build cache (107 GB, 12 reclaimable): `docker builder prune` needs your OK.

## EXACT next step
research-think paper / T5: write sec VI G-K from T9-T13, F4, F5 (\input the new tables; tex:468 Deltacom numbers now in T11_deltacom); fix F1-F5; rewrite Discussion + Conclusions; trim abstract (307 words); check TNSM page limit (14 pp now, before VI G-K). D32 re-eval + P3 DONE 12-10; TA_ci part 2 + T11g on P3 DONE 12-15. FOR research-think before T5 text: Geant2012 n=0 per decision - step = +0.94 [+0.40,+1.54] (episode bootstrap) excludes 0 (K27 used a 2.28 bar); check the 'step learns as well' wording in abstract/conclusions (step - ECMP +3.45 [+2.65,+4.20]). Deltacom LC per decision - step n=8 -0.46 and - ECMP n=8 -1.22 (seed-range, both exclude 0). K29 magnitude block for the tex:556 limitation sentence. paper.md is over its 60-line budget: condense when editing.

## Read next
paper.md ('To do', 'Also pending'); decisions.md D36; experiments/E042-credit-decomposition.md.
