# E043 — Difference reward (blame-share) holds the system table? KILL-2'
- Avenue A025 (strategy-plan rev 1 AVENUE #3) · claims D1-D3 (next paper, not Paper 1) · D38 · follows K17, K18, K23 (E030/E039). Host: server (infra.md).
Status: DESIGNED 2026-12-20, not implemented. Pedro chose the blame-share proxy and the 3-arm DQN design (D38).

## Reward (definition fixed by Pedro, D38; changing it = must_ask)
For a live decision placing flow f (agent a, dest d, path k), with dl, dr = f's delivered/dropped packets after ingress:
  r_diff(f) = dl/(dl+dr) - B_f/(dl+dr),   B_f = sum over (node v, step t) of s_f(v,t) * sum_{g != f} D_g(v,t)
  s_f(v,t) = f's packets queued/forwarded at v in step t / all packets at v in step t;  D_g(v,t) = packets of flow g dropped at v in t
  by link congestion or buffer overflow. TTL drops excluded (routing length, not congestion). Packets with no flow_id (background)
  are victims (count in D) but never blamed. Same samples, horizon (gamma 0) and TAIL_STEPS filter as --credit flow; only r changes.
Sanity (unit test): per (v,t), sum_f s_f = 1, so sum_f B_f = total congestion+overflow drops minus self-blame terms; check on a smoke episode within 1e-6.

## Hypotheses (pre-registered 2026-12-20; noise: Deltacom seed spread ~0.6 pp in E030, SP-86 <=1.3 pp REF)
- Validity gate: at warm end (ep 49 track) every seed ~table (Deltacom ~86-87, SP-86 ~97, table_agree >= 0.95). Fail -> E043 void, fix warm start.
- H1 (KILL-2', D1) dcW final n=0 mean of 3 seeds: >= 86 -> GO (diff credit holds the system table) · <= 82 -> DROP A025 (proxy insufficient;
  write as open problem) · 82-86 -> inconclusive: one design iteration (Pedro picks), then stop.
- H2 (control) spW final n=0 >= 96.0 (E030 spW 96.95). Below -> FLAG (diff reward harms the aligned case); no GO without explanation.
- H3 (D2, read only if GO) dcC share of gap closed = (dcC - 80.4)/(87.35 - 80.4); report with seed range. >= 0.3 = cold start worth a paper arm.
- Reference: own-flow E030 dcW 80.30, dcC 80.53, spW 96.95; ECMP 80.4; E026 table 87.35 (Deltacom) / 96.98 (SP-86).

## Change / config
- src/maddpg_clean/network_environment.py: optional blame log behind a flag (default off): per step, per node, packet count by flow_id
  and congestion/overflow drops by flow_id (or accumulate B_f online). No change when off: E030 reruns must be bit-identical (check one smoke).
- src/idqn_control.py: --credit diff (DQN path only; assert learner dqn), uses the blame log; --warm-table allowed with diff.
- scripts/runs/run_E043.sh copied from run_E030.sh: arms dcW (Deltacom warm, flat eps 0.05), spW (SP-86 warm), dcC (Deltacom cold);
  train n=0, fixed hotspot, 750 eps incl. 50 warm, track every 100 + warm end, final eval n=0/4/8 20 paired eps (traffic seed 20240601), seeds 0-2.
  Tables data/results/E026_{dc,sp}/table_best.json. Output host_data/results/E043/.
- Cost: 9 runs x ~6 h (E030 scale; blame log adds overhead, measure in smoke), 2 chains per seed -> ~1-1.5 days wall, CPU only.

## Contract (the agent may act alone only inside this block)
```yaml
contract:
  budget: {gpu_h: 0, cpu_runs: 9, max_relaunches: 2, max_sessions: 4}
  may_do_alone: [implement behind flag, unit+smoke test (incl. blame conservation and flag-off identity), deploy on server via git push + git pull,
                 status, fetch, summarize, analyze]
  must_ask: [reward/metric definition change (incl. TTL handling, blame weights), baseline change, pre-registration edit, extra arms or learners,
             new avenue or off-strategy idea, docker rm/stop, any host other than server, paper/ edits]
  stop_when: [H1 decided, validity gate failed, 2 relaunches failed, budget spent, NaN/OOM twice, smoke run > 3x E030 per-episode time]
  on_stop: write verdict + "Open for Pedro" in STATE.md; never start the next E### without a D#
```
## Success / guardrails
- Flag off = identical to E030 code path (smoke diff). Blame conservation test passes. Server disk >= 20 GB free before deploy (39 GB on 12-16).
- Paper 1 writing has priority: E043 must not touch paper/ or the Paper 1 tables.
## Status
## Results
## Verdict
