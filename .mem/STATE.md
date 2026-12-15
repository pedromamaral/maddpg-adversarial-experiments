# STATE — 2026-12-14 (literature refresh done, verdict WRITE)

branch main @ bb0922c; this session's .mem edits (strategy.md, paper.md, STATE*) not yet committed. LaTeX build files untracked.
phase 12-14: research-think strategy = lit refresh (D35). IEEE Xplore 2026 + arXiv/web. Verdict WRITE: G1/G3 stand; 4 papers to add (strategy.md 'Lit refresh 2026-12-14'; paper.md 'Also pending'). Previous: E042 MIXED accepted (K30, 12-13). History: STATE-archive.md (D32re detail moved there 12-14).
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; rebuild E040.json by hand.

## What changed (12-14)
- strategy.md: lit refresh block. New: LOGGIA (Boltres+, TMLR 9/2026; team goodput reward, beats SP on <=27 nodes, no telemetry ablation -> consistent with K27, G1 open); PackeRL (2024, missed 10-14); Filippini CNSM26 (reward shaping, decentralized LEO routing); Rios-Guiral COMST 2026 survey (no credit assignment).
- Bib Routing_v2.bib has only 12 entries; none of the strategy.md literature (DRL-OR, CMRL, MAGNNETO) is in it yet -> T6.

## Latest results (interpretation in K#/cards)
E042 (K30): MIXED, accepted 12-13; live-only step reward A 93.20, C 92.56 vs flow 96.9/97.3; B diverged (FLAG).
E041r1 (K28): H1 REFUTED (SNR_step Geant/SP-86 0.88 [0.61, 1.27]). E040 s2 (K27): both credits learn on Geant2012 10x; C1 credit effect SP-86 only.
K29: restore_intact link order; K21-K23 unchanged, E033 +0.78. E039 (K23), E038 (K24), E037 (K10), E036 (K25), E035 (D26 gate PASS), E034 (K21). D25: no GNN in Paper 1.

## Active runs
None. D32proof: DO NOT use its fail8 cells.

## Open problem
Deltacom missed headroom is credit, not search (K23); one-matrix TE (K25); demand-robust table not run (limitation). K21 load vs path-set change open (A051, default limitation).

## Task list to publish (D23)
Paper 1: T1-T3 done · T4 part 1 done · E042 MIXED · literature refresh DONE 12-14 · T5 draft results/discussion, fix F1-F5, add new related work · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 after Paper 1 submission.

## Open for Pedro
- Untrack .mem/results/E041.json: `git rm --cached .mem/results/E041.json && git commit -m 'untrack E041 record'` (hook blocks it).
- Server disk 28 GB free (96%); ours ~5 GB host_data + 36 GB image; only lever is the shared docker build cache (107 GB, 12 reclaimable): `docker builder prune` needs your OK.
- Done 12-15 (commits 570a223, d0a904f): D34 comment dropped; A050 prose check passed (no claim rests on a zero-crossing CI); D36 restore_intact unchanged for Paper 1, limitation sentence in Discussion, T5 adds its K29 number via paper1_tables.py.
- Lit refresh (Pedro OK 12-15): LOGGIA + PackeRL rows and bib added to tab:soa_overview. Pending: Filippini CNSM26 row (agent/algorithm/critic need the IEEE PDF via VPN browser); Rios-Guiral COMST is a survey, no row: cite in related-work prose (T5). LOGGIA/PackeRL critic + output columns come from HTML summary: check against PDF in T6.

## EXACT next step
research-do / paper (T4 part 2 then T5): T9-T13, F4, F5 (E039 row), T7 + E018, T11_deltacom then Deltacom numbers in sec:credit; T13 uses E033 +0.78. Then T5 text incl. related-work additions from strategy.md 12-14 block. paper.md is 64 lines (budget 60): condense when editing.

## Read next
paper.md ('To do', 'Also pending'); strategy.md 'Lit refresh 2026-12-14'; experiments/E042-credit-decomposition.md.
