# Strategy (2026-10-14, from strategy-plan rev 0)
lit-graph: /Users/pedroamaral/Library/CloudStorage/OneDrive-FCTNOVA/Docencia/Research/lit-graph/drl-routing-adversarial

Source: OneDrive-FCTNOVA/Docencia/Research/lit-graph/drl-routing-adversarial/strategy-plan.md (2026-10-14 22:57).
Digest copied verbatim below; full plan has feasibility matrix, open-source unlocks, ranking, avoid-list.

date 2026-10-14 · topic drl-routing-adversarial · status: new (revision 0) · chosen: AVENUE #1 (+#6 folded in) now; AVENUE #3 as gated C5; AVENUE #2 next paper
RQ: in online per-flow MARL routing, does reward granularity decide whether agents learn, what do they learn, and can counterfactual credit make them use current state?
C1 step/team reward -> no learning; per-decision flow credit -> learning, for DQN and MADDPG (K05) [have]
C2 once credit is fixed, architecture is secondary (K06,K07) [have]
C3 learned policy = demand-robust static table (shuffle <1 pp, K08); NEW: compare with a stochastic-optimal static table (AVENUE #6)
C4 learners capture static headroom only (SP-86 yes, Deltacom no) (K10-K12,K16) [have, E025/A029 pending]
C5 (gated) per-flow difference reward recovers part of greedy's state-dependent gain on Deltacom AND makes telemetry shuffle cost > noise (A025)
gaps: GAP#1 no state-use tests in DRL routing (0/15 papers) · GAP#2 no ECMP+adaptive+stale baselines together (0/15) · GAP#3 credit schemes not compared in online per-flow routing (partially filled by CMRL/Teal) · GAP#4 static vs state headroom never separated
novelty (narrowed): first controlled comparison of credit schemes for the same online per-flow routing task, with observation ablations showing what is learned and a two-topology static-vs-state decomposition
venues: IEEE TNSM (primary, no mandatory APC); IEEE/ACM ToN if C5 passes
topologies: SP-86 = primary (C1-C3; static-headroom case of C4; 3x) · Deltacom = contrast (C4 no static headroom; C5 target; 8x) · every new run (A028, #6, C5) reports both
SP-86 release: operator anonymised ("a real 86-node service-provider topology (operator anonymised) with synthetic link capacities"); released with code
baselines (ours, PDR %): ECMP 91.4 / greedy 95.7 / greedy_stale2 93.7 SP-86 3x n=0; ECMP 80.4 / greedy 84.9 Deltacom 8x
literature (not comparable: MLU, fluid): MAGNNETO within 2% of SRLS, 10.1109/tccn.2023.3235719 · CMRL diff-reward MARL TE, 10.1109/tnsm.2024.3454282 · DRL-OR per-flow MAPPO, 10.1109/infocom42981.2021.9488736 · Dealing With Changes MA-DQN vs ECMP (dest-only obs), 10.1109/tnsm.2023.3287936
A028 target: DRL-OR, https://github.com/netlab-lcy/DRL-OR (MIT) -> port reward+observation+pretraining into our simulator; NOT its Mininet testbed on the shared server
other code: MAGNNETO-TE (MIT) · Teal (MIT) · Repetita (no licence) · Topology Zoo (cite)
KILL-1 (A029/E025, wk 1-2): Deltacom system PDR of table-for-all >= greedy - 1 SE -> externality story wrong: drop A025, rethink C4/C5
KILL-2 (A025, end wk 5; reference revised D19: also report share of the ECMP -> E026 system-table gap closed): diff-reward Deltacom 8x, 3 seeds. PASS = PDR > 80.4 by >= 1.5 pp (>2 SE) AND telemetry shuffle > 1 pp. FAIL -> C5 as open problem, submit at month 3
KILL-3 (A028, wk 4): DRL-OR port not end-to-end -> report "DRL-OR-style" learner (its reward+obs in our learner)
KILL-4 (A030): stochastic-optimal static table beats learners by > 1 pp -> C3 becomes "learners approximate the robust table imperfectly"
do-not-pursue: imported into avenues.md as dropped (A001-A009, A019, A003/A026, Teal/MAGNNETO training now)
constraints: Pedro + Claude only; 1 shared server (16 cores, 1x 2080 Ti); submit Paper 1 ~2027-01-14 (3 mo), slip to 4-5 mo only if KILL-2 passes

## Corrections since the digest (2026-11-05; digest above kept verbatim, these override it)
- C4 / topologies line: Deltacom is NOT 'no static headroom'. Held-out static table 87.35 vs ECMP 80.4 (K11); learners miss it. Current wording in project.md.
- C3: static in normal operation only; failure-trained DQN uses state under failures (K21).
- A028 done (K19); A030 done, KILL-4 not triggered on SP-86 (K11); KILL-1 passed (K17). Open: KILL-2.
- Paper 2 RED condition ('until a state-using learner exists') is now partly met (K21) -> gate A042, no attack work before it.

## Risk
Reviewers read C3/C4 as a negative result; framing must be "what is learned + why".
Literature numbers are MLU/fluid -> no direct head-to-head; A028 (in-simulator port) is the only fair comparison.

## Gate 2026-10-14 (after lit digest) -> ITERATE
Missing for paper: A029/E025 (KILL-1, running) · A028 DRL-OR-style port (G1, reviewer question) ·
A030 stochastic-optimal static table (C3 strength) · A025 only if KILL-1 passes (C5, optional for TNSM).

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
