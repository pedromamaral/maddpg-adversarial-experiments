# E042 — what inside "per-decision credit" makes SP-86 learn (reward, live-only samples, or horizon)
- Avenue A053 · claims C1 · D35 · follows K05, K28, K04. Host: server (CPU only).
## Why
K05's step-vs-flow contrast changes three things at once (idqn_control.py:535-608): (1) reward: per-agent mixed step reward -> the flow's own delivered share; (2) samples: all 21 destination choices per agent-step -> only choices that placed a flow; (3) horizon: gamma 0.95 + target net -> gamma 0. For MADDPG the step arm also comes from another pipeline (standalone runner) than the flow arm (idqn_control).
## Hypotheses (written 2026-12-11, before any code; confirmatory)
Reference (same eval, existing): flow DQN 96.9, flow LC 97.3, step DQN 91.1 (88.0-93.1), ECMP 91.4, greedy 95.7; SP-86 3x, n=0, 20 paired eps.
- H1 (the reward is what matters, C1 stands): all three new arms keep mean n=0 PDR <= 92.9 (ECMP + 1.5) and no seed reaches 95.
- H0 (it is not the reward): at least one arm has all 3 seeds >= 95 -> C1 and the title must be reworded to what that arm isolates.
- Anything else: MIXED; report the arms, C1 says the reward contributes, no 'decides'.
- Reading per arm if H0: A or C learns -> training only on live choices (not own-outcome reward) suffices; only B learns -> live choices + the discounted horizon suffice. A fails and B learns, or the reverse -> horizon matters.
- Not separated: step reward on all choices with gamma 0 (no arm); reward timing (arms A, C see only the step in which the flow was placed, while flow credit waits for its outcome: A/C alone failing is weak evidence for H1, B is the fair arm).
## Change / config
Same recipe as the existing flow arms: configs/v2_pilot4_lc.json (3x), fixed hotspot, no failures in training, 750 eps, seeds 0-2, eval n=0/4/8.
| arm | learner | reward | samples | gamma |
|---|---|---|---|---|
| A | DQN | per-agent step reward at the placement step | live only | 0 |
| B | DQN | same | live only | 0.95 + target net |
| C | MADDPG-LC (idqn_control) | same | live only | 0 |
- Code: one new --credit value (e.g. step-live), default behaviour unchanged. A, C: swap the flow sample's reward for _credited_rewards at d['step']. B: also needs next observation + target-net max at the same destination.
- Flags must equal the original flow arms' (idqn_p4, ac_local_p4: check ~/idqn/run_ac.sh on the server before launching).
- Keep decision filters identical (TAIL_STEPS, flow outcome > 0). Output host_data/results/E042/<arm>_s<s>/. Read n=0 only for the verdict.
## Contract (confirmed by Pedro 2026-12-11)
```yaml
contract:
  budget: {gpu_h: 0, cpu_h: 150, code_days: 1, max_relaunches: 2, max_sessions: 4}
  may_do_alone: [implement behind flag, smoke test, git push + git pull deploy on server, launch the 9 runs, status, fetch, summarize, analyze against this card]
  must_ask: [reward definition change, extra arms or seeds, pre-registration edit, change to existing step/flow code paths, docker rm/stop, any host other than server/local, paper/ edits]
  stop_when: [verdict written, smoke run shows the 9 runs exceed the budget, 2 relaunches failed, NaN twice, 2026-12-18 without a verdict (-> limitation sentence in the paper)]
  on_stop: write verdict + "Open for Pedro" in STATE.md; never start the next E### without a D#
```
## Success / guardrails
- Default --credit flow reproduces an existing run's first episodes exactly (same seed) after the code change.
- Samples per episode in A/B/C equal the flow arm's count within traffic noise; loss finite.
- High stakes (title claim): analysis-reviewer before the verdict.
## Status
DEPLOYED 2026-12-11 12:54 UTC (@1bf3d18, tools/run_E042.sh; --credit step-live). 9 runs in parallel, ~19 s/episode -> ~4-5 h, ~45 cpu-h.
Smoke/guardrails PASS: flow path unchanged by the edit (DQN = pre-edit 4877368 exactly; MADDPG-LC = ac_local_p4 exactly, 8 eps). idqn_p4 itself was trained at a690385 (reproduced there); 9edf460 added one random.choice per episode, so later DQN runs use another RNG stream: not an effect, only no seed pairing. Samples/episode identical to the flow arm while eps = 1 (243/235/242), losses finite.
Noted before any result: mean step-live reward is ~0.08 vs ~0.92 for flow credit, with a small spread. Arm C keeps the entropy bonus 0.01, so a C failure could come from reward scale vs entropy; weak evidence alone. DQN arms have no entropy term.
## Results
## Verdict
