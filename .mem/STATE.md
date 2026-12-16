# STATE — 2026-12-16 (T5 step 3 done: F1-F5 fixed, v2 GNN text removed)

branch main @ 1b147ba (+ this STATE commit). LaTeX build files untracked. Paper builds locally: 14 pp, 0 undefined.
phase 12-16b: repo cleanup (Pedro's choices: git rm + archive results; paper/ = Paper 1 only; students out, archive_v1 kept). Moves done by Claude: paper/paper1_v2/* -> paper/ (figures now tracked, LaTeX build files ignored); launchers -> scripts/runs/; root scripts -> scripts/; attack tools/configs + roadmap -> paper2/; 12 unused result dirs -> host_data/archive_v2/results/. paper1_tables.py OUT = paper/; tables byte-identical after regen; build 17 pp, 0 undefined. README rewritten. Deletions pending (Open for Pedro).
phase 12-16a: T5 step (3) DONE (1b147ba): F1-F5 fixed; v2 GNN text removed per D25; Discussion 'Third' + limitations and Conclusions para 1 rewritten in D37 order (so step 4 partly done). Build 0 undefined, 17 pp. Pre-edit copy: scratchpad paper1_v2.pre-T5s3.tex.
phase 12-15e: T5 step (2) DONE: sec V 'Static Routing Tables' + VI G-K (T9-T13, F4, F5) written; numbers from tables/TA_ci; build 0 undefined but 17 pp (was 14). Pre-edit copy in scratchpad only.
phase 12-15d: research-think paper, T5 step (1) DONE: title, \markboth, abstract (285->256 w), keywords, intro questions, contributions (old bullets 1+2 merged into what-is-learned + credit-scoped; old 'demand-robust' bullet folded in, F4). Pre-edit copy only in scratchpad. Build 14 pp, 0 undefined.
phase 12-15c: research-think strategy -> WRITE, no new runs (gate table: strategy.md 'Gate 2026-12-15'). Pedro: title+abstract lead with the strongest result -> D37.
Previous: 12-15b T4 part 2 (T9-T13, F4, F5 in paper1_tables.py); 12-14 lit refresh WRITE; 12-13 E042 MIXED (K30). History: STATE-archive.md.
Server disk 2026-12-16: 39 GB free (94%) after Pedro's builder prune; build cache 95 GB, 0 reclaimable (no further lever without -a).
Note: ssh alias "server" unresolved locally; use pedroamaral@10.26.110.14 (VPN; add `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record; rebuild E040.json by hand.

## What changed (12-15c)
- strategy.md: gate 2026-12-15 (novelty G1/G3 stand; SP-86 97.3 vs ECMP 91.4 / greedy 95.7; Deltacom 80.3 ~ ECMP << table 87.35; Geant 88.9 vs ECMP 84.5; no blocking ablation). Old 10-14 gate -> strategy-archive.md.
- D37: lead with C3/C4 (static table + failure reaction; headroom only where own-flow credit points at it; K11,K17,K23), which hold on all 3 topologies. C1 = scoped condition (needed SP-86 K05, not sufficient Deltacom K10, not needed Geant2012 K27). Supersedes D24/D34 title.
- paper.md framing: candidate title "What Multi-Agent RL Routing Agents Learn: Static Tables, Failure Reactions, and the Limits of Own-Flow Credit"; one-sentence framing reordered (credit clause must be re-added as scoped clause at T5).

## Latest results (interpretation in K#/cards)
E042 (K30): MIXED; live-only step reward A 93.20, C 92.56 vs flow 96.9/97.3. E041r1 (K28): SNR H1 REFUTED. E040 s2 (K27): both credits learn on Geant2012 10x.
K29 link order; K21-K23 unchanged. D25: no GNN in Paper 1. D36: restore_intact unchanged for Paper 1.

## Active runs
None. D32proof: DO NOT use its fail8 cells.

## Open problem (limitations in paper)
Why step credit learns on Geant2012 unexplained (K28 refuted SNR; K30 only: outcome info needed). Deltacom missed headroom is credit, not search (K23). K21 load vs path-set (A051). Demand-robust searched table not run (K25).

## Task list to publish (D23)
Paper 1: T1-T4 done · E042 MIXED · lit refresh done · strategy gate WRITE (12-15) · T5 draft results/discussion + D37 reframe, fix F1-F5 · T6 voice, bib, submit ~2027-01-14 (~4 weeks).
Paper 2: T7 PASS (D26) · T8 after Paper 1 submission (first: fix restore_intact, D36).

## Open for Pedro
- Repo cleanup, deletion part (hooks block Claude): review and run /private/tmp/claude-501/s/824482467644/scratchpad/cleanup_deletions.sh (git rm of v1 manuscript, students/, 10 v1 tools, 5 v1 configs, clean_outputs.sh; all in git history).

## EXACT next step
research-think paper (T5) continues at step (4): Discussion 'First' paragraph still credit-led (reorder to D37), gaps (i)-(iv) at tex:156 still credit-first, add K29 magnitude at the D36 limitation; then step (5) [ (5) page limit: now 17 pp -> condense (merge T2+T3, T1+T4, TA_ci to appendix). Open from step 2: three '% T5' numbers not yet emitted by paper1_tables.py (n=0 own-table cost, path-only shuffle n=8 E034, E026 search-start range); DRL-OR original INFOCOM'21 not in bib (cited liu2023scalable TPDS) -> T6. Step 1 done 12-15d; Pedro to check abstract wording. Gap: Deltacom learners' static-ness never shuffle-tested; abstract claims static only via SP-86/Geant evidence, keep it that way]: (2) sec VI G-K from T9-T13, F4, F5 (\input tables; tex:468 Deltacom numbers -> T11_deltacom); (3) fix F1-F5; (4) rewrite Discussion + Conclusions (add K29 magnitude block for tex:556 limitation); (5) check TNSM page limit (14 pp before VI G-K).
Wording: Geant2012 flow - step = +0.94, 3/3 seeds >0, below pre-reg bar 2.28 -> "small, consistent, not decisive"; step - ECMP +3.45 [+2.65,+4.20] -> step learns there. Deltacom LC per decision - step n=8 -0.46, - ECMP -1.22 (seed range, both exclude 0). Condense paper.md (64 > 60) when editing.

## Read next
paper.md (framing, 'Manuscript sentences now contradicted', 'To do'); decisions.md D37, D34, D36; strategy.md gate 2026-12-15.
