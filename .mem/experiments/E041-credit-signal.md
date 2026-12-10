# E041 — credit-signal (dilution) measurement across three graphs
- Avenue A052 · claims C1 · D34 · follows K04, K05, K10, K27. Host: server (CPU only) or local.
## Hypotheses (written 2026-12-09, before any code; confirmatory)
- Setting: rules-only rollouts under ECMP, 20 eps, traffic seed 20240601; SP-86 3x (configs as K05/E012), Deltacom 8x (v2_deltacom), Geant2012 10x (v2_zoo_geant2012_10x_s0). No training.
- Metrics per graph: A = PE agents; L = live share (agent-destination decisions per step that carry >=1 packet); SNR = mean |change in team step reward caused by flipping one live contested decision from its ECMP choice to least-loaded| / sd(team step reward), estimated by paired counterfactual re-runs of one step (K12-style paired method in own_flow_effect.py).
- H1 (dilution explains K05 vs K27): SNR(Geant2012) >= 2 x SNR(SP-86). Deltacom is not predicted (both credits fail there for alignment, K23).
- H0: SNR(Geant2012) <= 1.25 x SNR(SP-86) -> dilution does not explain it; C1 wording stays 'SP-86-specific'. Between 1.25x and 2x: report as is, no mechanism claim.
- Noise: bootstrap over the 20 episodes; a ratio whose 95% interval spans the band is inconclusive.
- SNR FIXED at implement (2026-12-09, before any full run; smoke only): the card's 'paired counterfactual re-run of one step' is replaced by the K12 natural experiment (ECMP randomises the path, so group differences are causal; no env snapshots, and a one-step reward window would miss delivery that happens later). Per contested decision (>=2 distinct paths, util spread > 0, step <= T-20, as own_flow_effect.py): ll = chose a least-utilised path; G = discounted return of the deciding agent's own step reward from the decision step (gamma 0.95, the step pipeline's), truncated at episode end; r = own flow's delivered share. SNR_step = |E[G|ll] - E[G|not]| / sd(G) (PRIMARY, used in H1/H0). SNR_flow = |E[r|ll] - E[r|not]| / sd(r) (context). Also dilution D = SNR_flow / SNR_step. 95% CI of SNR_step(Geant)/SNR_step(SP-86) by episode bootstrap (2000 draws, graphs resampled independently). Tool tools/credit_signal.py; compare tools/e041_compare.py.
- Original note: exact SNR definition may be fixed at implement BEFORE the first full run (smoke on 1 ep allowed); any change after seeing full numbers = pre-registration edit (ask).
## Change / config
- Extend tools/own_flow_effect.py behind a flag (--credit-signal) or new tools/credit_signal.py; existing outputs unchanged. Output host_data/results/E041/<graph>.json.
## Contract (the agent may act alone only inside this block)
```yaml
contract:
  budget: {gpu_h: 0, cpu_h: 12, code_days: 2, max_relaunches: 2, max_sessions: 3}
  may_do_alone: [implement behind flag, smoke test, git push + git pull deploy on server, status, fetch, summarize, analyze against this card]
  must_ask: [SNR/metric definition change after full numbers seen, baseline change, pre-registration edit, extra graphs or loads, any training run, docker rm/stop, any host other than server/local, paper/ edits]
  stop_when: [verdict written, 2 code days spent without a smoke-tested tool (-> drop, C1 wording 'SP-86-specific'), 2 relaunches failed]
  on_stop: write verdict + "Open for Pedro" in STATE.md; never start the next E### without a D#
```
## Success / guardrails
- Sanity: live share at SP-86 3x reproduces K04 (~3% at k=4 3x) within a factor 1.5, else flag the tool.
## Status
DEPLOYED 2026-12-09 23:09 UTC (@5fa5b11, tools/run_E041.sh). Smoke (SP-86 3x, 1 ep): live_share_k04 0.0295 vs K04 ~3% -> sanity guardrail PASS (first smoke used placement share 0.0031, a different quantity; K04 definition added before any full run). snr_step/snr_flow not looked at beyond the smoke.
proposed 2026-12-09, after P4 (paper rescope) and P3 (D32 re-eval). Contract defaults confirmed by Pedro 2026-12-09.
## Results
Fetched 2026-12-09 23:27 (.mem/results/E041.json). SNR_step and flow/step columns INVALID, see Verdict.
| graph | A | live_k04 | contested | SNR_step | SNR_flow | flow/step |
|---|---|---|---|---|---|---|
| SP-86 3x | 14 | 0.0303 | 4632 | 0.2376 | 0.5140 | 2.16 |
| Deltacom 8x | 14 | 0.0629 | 4655 | 0.1677 | 0.1430 | 0.85 |
| Geant2012 10x | 14 | 0.0725 | 10992 | 0.1645 | 0.5993 | 3.64 |
SNR_step(Geant)/SNR_step(SP-86) = 0.692, 95% [0.417, 1.037]; SNR_flow ratio 1.166 [1.035, 1.313].
## Verdict
2026-12-10: INCONCLUSIVE (FLAG, instrument error): no verdict on H1 or H0. SNR_step, its ratio and flow/step are INVALID (also in results/E041.json, not edited).
- Cause: tools/credit_signal.py takes G from env.step's out[1], the engine's legacy reward (network_environment.py ~1080-1101: adjacent-bandwidth tiers +1..-5, own chosen-path bottleneck util, drops, variance; 0 if idle). No learner trains on it: step MADDPG and step DQN use _credited_rewards(info, ...) (standalone_experiment_runner.py:288-289, idqn_control.py:538-541). Bottleneck util also makes 'least-loaded' raise G mechanically. The nominal 0.692 [0.417, 1.037] (<= 1.25) would read as H0, but on the wrong variable.
- Still valid (do not use out[1]): live share 3.0 / 6.3 / 7.3 % (SP-86 / Deltacom / Geant2012); SNR_flow 0.514 / 0.143 / 0.599, Geant/SP-86 1.17 [1.04, 1.31].
- Fix proposed (needs Pedro: metric change after numbers seen): G from _credited_rewards(info, reward_cfg, agent_hosts, _shared_flow_reward(info, reward_cfg)); same H1/H0 thresholds; also save step t, host, n_paths (ties can confound 'least-loaded'). ~10 min CPU, 1st of 2 relaunches.
- Scope even when fixed: SNR is per LIVE contested decision, so it does not test how often decisions are live; ECMP policy, one traffic seed.
- Found by analysis-reviewer, verified in code.
### Rerun E041r1 (2026-12-10, @7a1b954, training reward, approved by Pedro): FINAL verdict
| graph | live_k04 | SNR_step [95%] | SNR_flow | flow/step | stratified SNR_step (post hoc) |
|---|---|---|---|---|---|
| SP-86 3x | 0.0303 | 0.233 [0.166, 0.289] | 0.514 | 2.21 | 0.210 |
| Deltacom 8x | 0.0629 | 0.211 [0.159, 0.263] | 0.143 | 0.68 | 0.167 |
| Geant2012 10x | 0.0725 | 0.205 [0.153, 0.254] | 0.599 | 2.93 | 0.149 |
SNR_step Geant2012/SP-86 = 0.878 [0.609, 1.268]. Choices and delivery identical to run 1 (only the reward changed).
- H1 (>= 2x): REFUTED (upper bound 1.27).
- H0 (<= 1.25x): point estimate meets it, interval crosses the bound by 0.02 -> strictly INCONCLUSIVE, close to met. Post hoc, stratified by agent, distinct paths, tied least-utilised paths and episode quarter: 0.74 [0.53, 1.11].
- Reading: per-live-decision step signal is not stronger on Geant2012, so it does not explain K05 vs K27. Not tested: how often decisions are live (3.0 vs 7.3 %). No mechanism sentence in the paper.
- Instrument reviewed by analysis-reviewer on run 1; the rerun numbers were not sent to it again.
