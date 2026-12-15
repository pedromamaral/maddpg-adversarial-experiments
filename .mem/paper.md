# Paper plan (research-think paper-plan 2026-11-05; T3 of D23)

Paper 1 v2: paper/paper1_v2/paper1_v2.tex (IEEEtran, TNSM, ~2027-01-14; bib Routing_v2.bib). Numbers only via tools/paper1_tables.py -> tables/ figures/ numbers.json; plan agreed (D24), text changes at T5.

## Framing (D24)
Title (D37, 12-15; DONE in tex 12-15d: title, running head, abstract 256 w, 3 questions, contributions 5->4 bullets, C1 scoped in bullet 2): lead with what is learned, not credit. Candidate: "What Multi-Agent RL Routing Agents Learn: Static Tables, Failure Reactions, and the Limits of Own-Flow Credit". Old D24/D34 C1-led title superseded.
One sentence (D37 order): what MARL routing agents learn is a static table plus, if trained on failures, a failure reaction; and they reach static headroom only where own-flow credit points at it.
Consequence: per-decision credit is necessary, NOT sufficient. On Deltacom flow credit does not beat step credit or ECMP (K10).
The tex says "per-decision credit makes both learners work" unqualified: that sentence must be scoped to SP-86. Risk (strategy.md): must read as "what is learned + why", not as a negative result.

## Claims -> evidence -> artefact -> status
| claim | artefact | experiments | K | status |
|---|---|---|---|---|
| v1 step-reward MADDPG does not route (C1) | T1_v1 | E001,E002 | K01,K02 | ready |
| baseline realism, operating point | T2_realism, T3, F1 | E008,E009 | K13,K04 | ready |
| pilots fail; credit decides learning on SP-86 (C1) | T4_pilots, T5_credit, F2 | E004-E013 | K05 | ready |
| step vs flow credit on Deltacom (C1 scope) | row in T11 | E020-E022,E037 | K10 | ready: 3 seeds each, no credit effect on Deltacom (E037 branch 1) |
| architecture secondary (C2) | T6_architecture (drop the 4 GNN rows, D25) | E015,E018 | K06 | ready; method text: why no GNN + future work (A046) |
| static table at n=0 (C3) | T7_ablation (extend: add E018) | E012-E017,E032 | K08 | ready, tex needs fix (F1) |
| demand generalisation of learned tables (C3) | T8, F3 | E012-E015 | K09 | ready |
| best static table vs learners, both topologies (C3,C4) | NEW T9_static | E026,E026b,E031,E036 | K11,K20,K25 | ready: table does not transfer to shifts (E036 branch 2); add shift rows to T9 |
| failure-trained learners react to failures (C3) | NEW T10_failure | E018,E032,E034 | K14,K20,K21,K22 | ready: reaction shared (E034 branch 1), magnitude per learner |
| Deltacom: learners ~ECMP, ~7 pp table headroom missed (C4) | NEW T11_deltacom, F4_headroom | E019-E022,E026b | K10,K11 | numbers ready |
| why: own-flow optimum is selfish; coordinated changes (C4) | NEW T12_mechanism | E025,E027,E026b | K17,K18 | K17 ready; K18 low-medium |
| does credit undo the optimum, or is it not found? (C4) | in T12, NEW F5_warmstart (track PDR + agree vs episode, 4 arms) | E030 | K23 | ready: credit undoes it |
| published-method-shaped learner (G1) | NEW T13_drlor | E028,E032,E033 | K19 | numbers ready; E033 per-seed signs unchecked |
| C5 difference reward | future work only | — | K16 | out of paper (D23) |

## Outline (section -> claims -> artefacts; * = new text)
I Introduction: rewrite contributions, drop "1.5 to 5" as a general claim (F2).
II State of the art: keep; *add G4 (static vs state headroom never separated) and DRL-OR positioning.
III MMDP: keep; *state the own-flow vs system objective explicitly (needed for C4).
IV Learning models: keep; *one paragraph on the DRL-OR-style learner ("style", not a port).
V Environment and methodology: *Deltacom conversion, ttl 50, 8x (E019, D09); *static table search; *own-table extraction.
VI Results [G-K drafted 12-15e: labels sec:static/failure/deltacom/mechanism/drlor, tab:static/failure/deltacom/mechanism/drlor, fig:headroom/warmstart; methods subsec:tables (searched/own-flow/own table); F renamed 'a static routing table'; tex:468 placeholder replaced]
 A step reward does not route -> T1 | B why: credit over sparse decisions | C realism -> T2,T3,F1 |D credit decides -> T4,T5,F2 | E architecture secondary -> T6
 F what is learned: a static table in normal operation -> T7,T8,F3 (fix F1)
 G* how good is that table: searched table vs learners, SP-86 -> T9 (K11; decays under failures, K20)
 H* failures: state use where tables stop -> T10 (K14,K21; K22 only as observation)
 I* second topology: credit no longer points at the headroom -> T11,F4,T9 (K10,K11)
 J* why -> T12,F5 (K17,K18,E030)
 K* a published-method-shaped learner -> T13 (K19)
VII Discussion: *rewrite (F3): credit necessary not sufficient; reporting checklist stays; limits below.
VIII Conclusions: *rewrite; future work = difference reward (A025), third topology (A043), feature-wise reaction (A040).
K12 (E023) left out (own_flow/ JSONs now local, 12-15, but not in paper1_tables.py); K17+K18 carry the argument. K16: one sentence at most.

## Manuscript sentences now contradicted (fix at T5)
F1 sec:what line ~496: "for every learner ... less than one point ... at four failed links". T7 omits E018, which pays 1.38 (K21).
F2 abstract, contributions, conclusions: "beat ECMP by 1.5 to 5 points" is SP-86-specific (K10).
F3 discussion: "adaptivity has a small and fragile value", "needs no telemetry at decision time", "did not find a regime in which
   a learner adapts", "one topology" and second-topology future work: all stale against K11,K19,K20,K21.
F4 "demand-robust" for the searched table: REFUTED by E036 (K25), say "on the training demand" in C4 text and F4_headroom caption. Keep the word for learned changing-hotspot tables only (K09), with the failure caveat (D20,D22).
F5 any sentence that the learned policy "ignores" or "does not read" state: say it behaves as a static table on realised telemetry (shuffle, K08) but remains a function of path telemetry: adversarial values, each inside its normal range, still move it (E035, E038, K24, D30). Do not write 'only out-of-range' or 'in-distribution'. One sentence in discussion pointing to future attack work.

- [D34, 2026-12-09, DONE 12-09 except: Deltacom numbers + sec I/J refs (T5, need T11_deltacom from E037/E021, server-only), E041 mechanism sentence (2 '% D34'/'% T5' comments in tex); abstract now 307 words, trim at T5/T6; title 'Credit Assignment, not Architecture: When and What ... Learn in Provider Networks' (confirmed 12-09)] C1 everywhere (title, abstract, intro, sec credit, conclusion): 'credit decides whether MARL routing learns' -> scoped: necessary where team reward is sparse (SP-86), not sufficient (Deltacom), not needed on Geant2012 (K27). Add Geant2012 as third graph (step/flow/ECMP/greedy n=0/4/8 row) in scope paragraph; mechanism sentence from E041 if it supports, else 'SP-86-specific' wording.

## To do in tools/paper1_tables.py (T4)
Done 12-15 (T4 part 2): T9_static, T10_failure (covers E018; T7 unchanged), T11_deltacom (E020+E037 step, E021, E022, E030 dcC, E028), T12_mechanism (E025/E027, E026b credit, E030/E039 warm), T13_drlor (E033 n=0 SP native +0.78, K29), F4_headroom, F5_warmstart; all match LEDGER. D32 re-eval + P3 DONE 12-10 (156 jobs; TA_ci 52/52 episode bootstrap). TA_ci part 2 DONE 12-15 (39 rows: Geant2012 episode bootstrap; T9-T13 seed-range); T11g on P3 (all rows same 20 eps, K27 caveat gone). TA_ci is 91 rows: trim for the appendix at T5. Merge candidates T2+T3, T1+T4; check TNSM page limit before T5.
Done 12-02: GNN rows out of T6/T7 (+ Neigh. column, tex tabular fixed; T1 v1 GNN rows kept, D33: T5 adds one sentence in sec v1); E033 +1.00 is 3/3 seeds (+1.61/+0.64/+0.74), quotable [SUPERSEDED: use +0.78 (+0.60/+0.35/+1.41), K29; nofb level 94.78/95.30/95.73]; TA_ci.tex 52 headline deltas (seed-range stopgap, D32).

## Also pending
- Lit refresh DONE 12-15: LOGGIA, PackeRL, Filippini rows in tab:soa_overview; Rios-Guiral COMST cited tex:86, end of credit-assignment subsec, baselines subsec ('mostly compares against shortest path'; claims checked vs HAL hal-05398965). T6: check LOGGIA/PackeRL critic+output cells vs PDF.
- [D34] P3: E040 flow arm ECMP/greedy in idqn_control on the same episodes (ride on D32 re-eval); removes K27 cross-pipeline caveat.
T6: Pedro rewrites in own voice; Routing.bib, author photos, acknowledgement placeholders. SP-86 release wording per strategy.md. Paper 2: gate A042 PASSED (D26), restart after Paper 1 submission (paper/PAPER2_ROADMAP.md).
