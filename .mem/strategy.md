# Strategy (2026-12-20, from strategy-plan rev 1)
lit-graph: /Users/pedroamaral/Library/CloudStorage/OneDrive-FCTNOVA/Docencia/Research/lit-graph/drl-routing-adversarial
Digest verbatim below (rev 0 digest + 11-05 corrections -> strategy-archive.md). Full plan: matrix, unlocks, ranking, plans.

date 2026-12-20 · topic drl-routing-adversarial · status: revision 1 · chosen: AVENUE #1 finish + submit (no new runs); next = AVENUE #5 (Paper 2, unblocked); then AVENUE #3 (diff reward) behind its kill experiment; #2 moonshot
#1 Paper 1 (TNSM, submit ~2027-01-14): claims as in repo .mem/project.md and D37 (lead C3/C4; C1 scoped). Only adds from this revision: related work (below). No runs.
#5 RQ: flow-credit routers behave like static tables on realised telemetry (shuffle <1 pp, K08), so is their attack surface also small? K24 says no: lies about path telemetry steer them, even when each value is inside its normal range (D30)
#5 claims: P1 in-range path_util lies cost 5-8 pp at n=0 beyond in-range random, on DQN and MADDPG LC/CC (K24, have) · P2 damage measured against each victim's ceiling and with a budget-matched random control (methodology reused from paper2/ROADMAP.md) · P3 shuffle-insensitivity is not robustness: insensitivity to realistic noise does not imply robustness to worst-case values (core message) · P4 (to build) a cheap defence: plausibility/consistency check or runtime rule guard (ReGuard-style), costed in clean PDR
#3 RQ: does a per-flow difference reward keep the system-optimal static table that own-flow credit undoes (K17, K18, K23), and does it learn that table from a cold start?
#3 claims: D1 warm start on the E026 table on Deltacom 8x holds >=86 under diff reward (own-flow: falls to ~80, K23) · D2 cold start closes a share of the ECMP 80.4 -> 87.35 gap (D19) · D3 SP-86 unchanged (~97, credit already aligned, K18)
gaps: GAP#5 (adversarial wired DRL routing) -> #5 · GAP#3+#4 (credit in online per-flow routing; static vs state headroom) -> #3 · GAP#1 (state use) -> #2 and the message of #5
novelty #5: first worst-case telemetry attack on MARL routing victims that pass a state-use (shuffle) test; quick search 2026-12-20 found no wired DRL routing telemetry attack. Closest work is ReGuard (NSDI'27; congestion control/ABR worst-case conditions, not routing)
novelty #3 (narrowed by MATE, arXiv 2611.01831, Nov 2026, which uses counterfactual difference rewards in MARL SRv6 TE per interval with MLU): ours is online per-flow, packet PDR, sparse decisions, and it tests whether the credit can HOLD a known system optimum (warm-start protocol of K23)
venues: #1 IEEE TNSM · #5 IEEE TNSM or Computer Networks (no APC) · #3 IEEE/ACM ToN if D1+D2 pass, else TNSM
baselines #5 (ours, SP-86 3x, PDR pp lost): out-of-range lure DQN E018 -7.4/-9.5/-11.0, MADDPG LC rhf -6.5/-6.9/-7.4, CC rhf -9.8/-9.7/-10.5 at n=0/4/8 (K24) · in-range lure -5..-8 at n=0, -3.6..-10.3 beyond in-range random (K24/E038) · ReGuard: 43-64% loss for CC/ABR controllers, arXiv 2605.04373, not comparable
baselines #3 (ours, Deltacom 8x n=0): ECMP 80.4 · own-flow learners 80.3 · warm own-flow ends 80.30 (K23) · E026 system table 87.35 held-out · greedy 84.9
must cite in Paper 1 (T6): Mao, Gong, Xiao, "Reward Design in Cooperative MARL for Packet Routing", arXiv 2003.03433 (global reward -> lazy agents, local -> selfish; mixed rewards; venue not stated) -> supports K17 · MATE arXiv 2611.01831 (counterfactual difference rewards, MARL TE) -> C5/future work
code/data: own simulator + checkpoints E018/E034 (SP-86) · DRL-OR https://github.com/netlab-lcy/DRL-OR (MIT; for #2) · MAGNNETO-TE https://github.com/BNN-UPC/MAGNNETO-TE (MIT) · Teal https://github.com/harvard-cns/teal (MIT) · Topology Zoo http://www.topology-zoo.org/ (cite)
KILL-5 (#5, week 1-2 after submission): fix restore_intact (D36), re-run the E038 in-range lure on E018 + one E034 MADDPG net. PIVOT if damage beyond in-range random < 3 pp at every n (the attack story would rest on the bug)
KILL-6 (#5, week 3): simplest detector (cross-agent consistency or per-slot range/rate-of-change check). If it removes >80% of the damage at <0.5 pp clean cost, the paper becomes attack + defence (still publishable); if no detector works, P4 becomes the open problem
KILL-2' (#3, replaces KILL-2): warm-start diff-reward learner on the E026 table, Deltacom 8x, n=0, 3 seeds, SP-86 control (same protocol as E030/E039). >=86 holds -> GO cold start · <=82 drifts -> DROP #3 (diff-reward proxy insufficient) · 82-86 inconclusive -> one design iteration, then stop
do-not-pursue: v1 victims and all pre-29-Sep attack numbers (A003, K15) · blanket attack re-run (A026) · more architecture work (A015-A019, K06) · A005-A009 learnability tweaks · Teal/MAGNNETO training before Paper 1 is out (A031) · DRL-OR Mininet on the shared server · new Paper 1 runs (gate 2026-12-15: WRITE) · A054/A055 (revision-only, D35) · why step credit learns on Geant2012 (K28 refuted, K30 MIXED): open problem, no more runs
constraints: Pedro + Claude; 1 shared server (16 cores, 1x RTX 2080 Ti, ~39 GB disk free 2026-12-16); no funding; limited Claude credits -> few, eval-only runs first; one phase per session

## Risk
Reviewers read C3/C4 as a negative result; framing must be "what is learned + why".
Literature numbers are MLU/fluid -> no direct head-to-head; A028 (in-simulator port) is the only fair comparison.

## Lit refresh 2026-12-14 (D35; IEEE Xplore 2026 + arXiv/web, 5 queries; no ACM/Springer hit)
Verdict: WRITE. No new work does controlled credit comparison or state-use ablation in per-flow MARL routing; G1/G3 stand.
Add to tab:soa_overview + bib (bib has 12 entries, none of these):
- LOGGIA, Boltres et al., arXiv 2604.02927, TMLR 9/2026: GNN link weights, ns-3 packet level, PPO + pretraining, global goodput (team) reward; beats shortest path on <=27-node topologies (GEANT2001, nx-S); neural baselines (MAGNNETO, M-Slim) fail under realistic delays; best fully local. NO telemetry ablation, no ECMP. Fits K27 (team reward learns on Geant-size) -> C1 scoped to SP-86 stays consistent; G1 still open.
- PackeRL / M-Slim, Boltres et al., arXiv 2410.10377 (2024; missed in 10-14 review): fluid-trained policies worse than static shortest paths at packet level. Cite for "baselines matter" (tex:70) and packet-level future work (tex:555).
- Filippini, Maggioni, Savi, CNSM 2026, 10.23919/CNSM71600.2026.11815086: decentralized LEO routing, shared policy; terminal reward sparse vs next-hop reward myopic -> shaped reward + curriculum. Reachability only (no congestion). Related-work support for C1 (reward granularity decides learning).
- Rios-Guiral et al., IEEE COMST 2026, 10.1109/COMST.2025.3632870 (RL for TE survey): no mention of credit assignment, sparse reward or per-flow; lists "genuine optimization vs overfitting" and interpretability as open challenges -> cite for G1/C3 motivation.
Optional (general MARL credit, not routing): arXiv 2601.21523 local rewards + dependence graphs.
Reviewer risk: "LOGGIA learns with a team reward" -> answer with K27 (Geant both credits learn) and scale (86 nodes, 0.6% live decisions).

## Gate 2026-12-15 (research-think strategy) -> WRITE, no new runs; framing question open for Pedro
| axis | status |
|---|---|
| novelty | G1/G3 stand after 12-14 refresh (LOGGIA, PackeRL, Filippini, COMST survey: none do credit comparison or state-use ablation in per-flow MARL routing) |
| best vs strongest baseline | SP-86 3x n=0: flow MADDPG 97.3 vs ECMP 91.4, greedy 95.7, best static 97.0 (K05,K11). Deltacom 8x: 80.3 ~ ECMP 80.4 << static 87.35 (K10,K11). Geant2012 10x: flow 88.91, step 87.98 vs ECMP 84.53, greedy 87.67 (K27) |
| effect vs noise | SP-86 credit effect large (step 92.7 vs flow 97.3, seeds within 0.2). Deltacom none (abs d <= 0.45). Geant flow-step +0.94, 3/3 seeds >0, below pre-reg bar 2.28 -> 'small, consistent, not decisive' |
| missing ablations | none blocking. Limitations: why step works on Geant unexplained (K28 SNR refuted, E042 only shows outcome info needed, K30); K21 load vs path-set (A051); demand-robust searched table; C5 diff reward = future work |
| reproducibility | 3 seeds/arm on headline cells; numbers via paper1_tables.py; link-order artefact disclosed (K29, mean -0.09); SP-86 anonymised release |
| venue fit | TNSM ok (measurement + methodology). Main risk: title leads with C1, which holds on 1 of 3 topologies; C3/C4 (static table, own-flow credit undoes system optimum, K17/K23) is the result that holds on all |
Risk to settle before T5 text: headline emphasis (C1-led title vs 'what is learned'-led title). Deadline ~2027-01-14 leaves ~4 weeks for T5+T6.
