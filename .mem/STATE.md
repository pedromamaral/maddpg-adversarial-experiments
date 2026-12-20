# STATE — 2026-12-20c (E043 running; Paper 1 T5 continues)

branch main @ bb023f2 (+ .mem commit). LaTeX build files untracked. Paper builds: 17 pp, 0 undefined.
phase 12-20c: research-do implement+deploy E043 @bb023f2 (engine blame_log behind flag, --credit diff, tools/test_E043_blame.py PASS, flow identity vs 927a18b PASS), launched 21:3x UTC.
phase 12-20b: research-think design E043 (D38, Pedro: run KILL-2' now): blame-share diff reward, DQN, dcW/spW/dcC x 3 seeds, card has contract. Committed 3e25b4c (rev 1 memory).
phase 12-20: research-strategist revision 1 (lit-graph drl-routing-adversarial/strategy-plan.md; digest in strategy.md). After Paper 1: #5 Paper 2 telemetry attacks (GREEN, ranked first; KILL-5 = restore_intact fix + E038 re-run, KILL-6 = detector), then #3 diff reward behind KILL-2' (warm start on E026 table, E030/E039 protocol), #2 audit = moonshot. New T6 cites: Mao et al. arXiv 2003.03433 (selfish/lazy agents ~ K17), MATE arXiv 2611.01831; ReGuard 2605.04373 for Paper 2 defence. lab-profile: disk ~39 GB.
phase 12-16b: repo cleanup moves done (paper/ = Paper 1, scripts/runs/, paper2/, 12 result dirs -> host_data/archive_v2/results/); tables byte-identical; README rewritten. Deletions pending (Open for Pedro).
phase 12-16a: T5 step 3 DONE (1b147ba): F1-F5 fixed; v2 GNN text removed (D25); Discussion 'Third' + limitations + Conclusions para 1 in D37 order.
Earlier: 12-15e T5 step 2 (sec V + VI G-K); 12-15d step 1 (title, abstract, contributions); 12-15c gate WRITE + D37. History: STATE-archive.md.
Server: 39 GB free (12-16). ssh alias "server" unresolved: use pedroamaral@10.26.110.14 (VPN; `< /dev/null`; no rg on server). macOS has no `timeout`.
Caution: tools/summarize_run.py does NOT read own_flow JSONs (E040) and overwrites .mem/results/<id>.json with an empty record.

## Latest results (interpretation in K#/cards)
E042 (K30) MIXED; E041r1 (K28) SNR H1 refuted; E040 s2 (K27) both credits learn on Geant2012 10x. K29 link order; D25 no GNN; D36 restore_intact unchanged for Paper 1.

## Active runs
E043 (runs.md): 9 runs, ETA spW/dcW ~03:30, dcC ~09:30 UTC 12-21. D32proof: DO NOT use its fail8 cells.

## Open problem (limitations in paper)
Why step credit learns on Geant2012 unexplained (K28, K30). Deltacom missed headroom is credit, not search (K23). K21 load vs path-set (A051). Demand-robust searched table not run (K25).

## Task list to publish (D23)
Paper 1: T1-T4 done · T5 steps 1-3 done, 4-5 left · T6 voice, bib, submit ~2027-01-14.
Paper 2: T7 PASS (D26) · T8 after submission: lit check, then KILL-5 (strategy rev 1).

## Open for Pedro
- Server leftovers from E043 smoke (rm blocked by hook): `rm -rf /tmp/e043smoke_1220` and `cd ~/maddpg-adversarial-experiments && git worktree prune` (a worktree add at /tmp/e043old may have been registered before the block; harmless).
- Repo cleanup deletions (hooks block Claude): review and run /private/tmp/claude-501/s/824482467644/scratchpad/cleanup_deletions.sh (may be gone after reboot; list is in 12-16b).

## EXACT next step
Two tracks. (A) after ~12-21 10:00 UTC: research-do status/fetch E043 (tools/runs_status.sh; check validity gate in dcW track at ep 49), then research-think analyze E043. (B) Paper 1:
research-think paper (T5) step (4): Discussion 'First' paragraph still credit-led -> reorder to D37; gaps (i)-(iv) at tex:156 credit-first; add K29 magnitude at the D36 limitation. Then step (5): page limit 17 pp -> condense (merge T2+T3, T1+T4, TA_ci to appendix). Open from step 2: three '% T5' numbers not emitted by paper1_tables.py (n=0 own-table cost, path-only shuffle n=8 E034, E026 search-start range). T6: DRL-OR INFOCOM'21 not in bib; add Mao 2020 + MATE. Pedro to check abstract wording. Deltacom static-ness never shuffle-tested: abstract claims static only via SP-86/Geant.
Wording: Geant2012 flow - step = +0.94, 3/3 seeds >0, below pre-reg bar 2.28 -> "small, consistent, not decisive"; step - ECMP +3.45 [+2.65,+4.20]. Deltacom LC per decision - step n=8 -0.46, - ECMP -1.22 (seed range, both exclude 0).

## Read next
E043 card + codebase.md (track A); paper.md (framing, 'To do', 'Also pending'); decisions.md D37, D34, D36; strategy.md (rev 1 digest, gate 2026-12-15).
