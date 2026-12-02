# Paper 1 plan archive (moved from paper.md; history, not read by default)

## (2026-12-02) Branches for pending results, all resolved (E030 K23, E034 K21, E036 K25, E037 K10)
| result | outcome | what changes |
|---|---|---|
| E030 | gate fails (warm end not near table) | void; fix warm start or drop J's causal claim |
| E030 | dcW <=82, spW ~97 | mechanism firm: credit undoes the optimum; title stands |
| E030 | dcW and spW both drift | forgetting; no conclusion on credit; K17/K18 stated as tentative |
| E030 | dcW >=86 | credit holds it, cannot find it: C4 becomes search + credit; dcD splits exploration vs cold start; abstract softens, title still stands on SP-86 |
| E030 | dcW 82-86 | inconclusive; report as such, A041 stays parked (D23) |
| E034 | >1 pp, 3/3 seeds, own table >1 pp lower, n=8 | reaction shared: C3 general for failure-trained learners |
| E034 | <=1 pp, own table ~ learner | C3 scoped to E018. Read DQN rhf first: E018 is fixed-hotspot, so E018 vs MADDPG rhf confounds algorithm and demand regime |
| E036 | table >= ECMP + 2.3 on both shifts | headroom holds across demand: C4 stated without demand qualifier |
| E036 | table within noise of or below ECMP on a shift | headroom is one-matrix traffic engineering: C4 and F4_headroom say "on the training demand" |
| E037 | step within noise of flow LC | no credit effect detected on Deltacom at this power; C1 stays scoped to SP-86 |
| E037 | step clearly below flow LC | credit helps on Deltacom too: C1 widens, D24 wording revisited |
Bonus: E030 dcC is the first plain flow-credit DQN on Deltacom; add it to T11 (K10 is MADDPG only).
