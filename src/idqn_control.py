#!/usr/bin/env python3
"""Positive control for the MADDPG routing agents: independent value-based learners.

The same 14 PE agents, observations, traffic and simulator as the MADDPG pilots,
but each agent picks, per destination, the path with the highest learned value
Q(o_i, agent_i)[d, k]; there is no actor and no gradient through a critic.
Decentralised training and execution: one Q-network shared by the agents (with an
agent one-hot), each acting on its own observation only.

Credit is per decision. With per-flow pinning (traffic.pin_paths_per_flow) only a
flow's first decision is applied, so each applied decision is a sample
(o_i, agent, destination, path) -> share of the flow's packets delivered, learned
by regression (a contextual bandit, gamma = 0). Decisions read from
NetworkEngine.decision_log, outcomes from NetworkEngine.flow_outcomes.

--credit step is the cross-over with MADDPG's reward: Q-learning (gamma = 0.95)
on the per-agent step reward the MADDPG pilots train on (_credited_rewards, i.e.
reward.credit / local_weight of the config), every destination's choice credited
with the agent's step reward, a factored Q per destination with a soft-updated
target network: the value-based twin of the factored LC critic.

--credit step-live (E042) keeps --credit flow's samples (only the choices that placed
a flow) but rewards each with the agent's step reward of its placement step; --gamma 0
regresses on it (like flow), --gamma > 0 (dqn only) adds gamma * max_k Q_target of the
agent's next observation at the same destination. Pass --gamma explicitly.

--train-failures draws a random number of link failures per training episode.
--train-random-hotspot draws a new hotspot per training episode (4 random sites'
BS and MECS as hot sources, 2 random CS as hot destinations, the shape of the
evaluation hotspot), so that no single static routing table fits all episodes.

--learner ac is MADDPG with per-decision credit: MADDPG's own ActorNetwork
(block_softmax) and factored CriticNetwork, one per agent, with the actor trained
through the critic exactly as MADDPG.learn does (straight-through one-hot of the
per-destination softmax, entropy bonus); only the critic's target changes, to each
applied decision's flow outcome. --critic local reads the agent's observation (LC);
--critic central reads all 14 agents' observations (CC, the 'observations'
central state of the v2 pilots).

After training, evaluates the greedy (epsilon = 0) policy like tools/run_eval.sh
(PDR across failure levels, through _attack_episodes) and scores its applied
decisions like tools/flow_choice_check.py; --eval-stale adds rollouts on
telemetry d steps old (policy_stale<d>). --eval-only re-evaluates a saved network.

    python src/idqn_control.py --config configs/v2_pilot4_lc.json \
        --out data/results/idqn_p4 --episodes 750 --seed 0
"""
import copy
import argparse
import json
import os
import random
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'maddpg_clean'))
from standalone_experiment_runner import (StandaloneExperimentRunner,  # noqa: E402
                                          _shared_flow_reward, _credited_rewards)

EVAL_SEED = 20240601      # the evaluation traffic seed of _attack_episodes
TAIL_STEPS = 20           # decisions this close to the episode end have unfinished flows


class QNet(nn.Module):
    def __init__(self, obs_dim, n_agents, n_dest, k):
        super().__init__()
        self.n_dest, self.k = n_dest, k
        self.net = nn.Sequential(nn.Linear(obs_dim + n_agents, 256), nn.ReLU(),
                                 nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, n_dest * k))

    def forward(self, x):
        return self.net(x).view(-1, self.n_dest, self.k)


class ActorCritic:
    """MADDPG's actor and factored critic per agent, critic fitted to flow outcomes.

    duelling: the critic's per-destination duelling head (CriticNetwork, factored).
    gnn: MADDPG's GNNProcessor encodes all agents' observations jointly over the
    full topology (transit switches as relay nodes) before the actors; as in
    MADDPG.learn, the critics read the encoding detached and the GNN is trained
    through the actor loss.

    gnn_stable: the original GNN, updated by all agents' actor losses with no
    normalisation, grew its features until the actors' softmax saturated (fixed
    decisions in 4 of 6 runs, 2026-10-09). Stable variant: LayerNorm on the GNN
    output, one GNN step per update round on the gradient averaged over the agents,
    and a GNN learning rate of alpha / 10.
    """

    def __init__(self, n_agents, obs_dim, n_dest, k, critic, alpha, beta, entropy,
                 duelling=False, gnn_adjacency=None, gnn_n_relay=0, gnn_stable=False):
        from maddpg_implementation import ActorNetwork, CriticNetwork, GNNProcessor
        self.n_agents, self.n_dest, self.k, self.central = n_agents, n_dest, k, critic == 'central'
        self.entropy = entropy
        c_in = n_agents * obs_dim if self.central else obs_dim
        self.actors = [ActorNetwork(obs_dim, 256, 128, n_dest * k, f'a{i}', '/tmp', device='cpu',
                                    head='block_softmax', block=k) for i in range(n_agents)]
        self.critics = [CriticNetwork(c_in, 256, 128, 1, n_dest * k, f'c{i}', '/tmp',
                                      action_input_dims=n_dest * k, head='factored', block=k,
                                      network_type='duelling_q_network' if duelling
                                      else 'simple_q_network').cpu()
                        for i in range(n_agents)]
        self.a_opt = [torch.optim.Adam(a.parameters(), lr=alpha) for a in self.actors]
        self.c_opt = [torch.optim.Adam(c.parameters(), lr=beta) for c in self.critics]
        self.gnn = None
        if gnn_adjacency is not None:
            self.gnn = GNNProcessor(obs_dim, 64, n_agents, adjacency=gnn_adjacency,
                                    n_relay_nodes=gnn_n_relay).cpu()
            self.gnn.device = torch.device('cpu')
            assert self.gnn.available, "torch_geometric is required for --gnn"
            self.gnn_stable = gnn_stable
            self.gnn_norm = nn.LayerNorm(obs_dim) if gnn_stable else nn.Identity()
            params = list(self.gnn.parameters()) + list(self.gnn_norm.parameters())
            self.g_opt = torch.optim.Adam(params, lr=alpha / 10 if gnn_stable else alpha)
            self._g_pending = 0

    @property
    def needs_all_obs(self):
        return self.central or self.gnn is not None

    def encode(self, all_obs):
        """[A, obs] numpy -> per-agent actor inputs [A, obs] (no grad)."""
        if self.gnn is None:
            return torch.as_tensor(all_obs, dtype=torch.float32)
        with torch.no_grad():
            return self.gnn_norm(torch.as_tensor(np.stack(self.gnn.process_observations(list(all_obs)))))

    def scores(self, states, others=None):
        """Per-path actor outputs [A, n_dest, k]. others: a past snapshot of all
        observations; agent a then sees its own current observation and the others'
        from the snapshot (the neighbour-shuffle ablation, GNN only)."""
        with torch.no_grad():
            if others is None:
                x = self.encode(states)
                out = [self.actors[a](x[a]) for a in range(self.n_agents)]
            else:
                out = []
                for a in range(self.n_agents):
                    mix = np.array(others, dtype=np.float32)
                    mix[a] = states[a]
                    out.append(self.actors[a](self.encode(mix)[a]))
            return torch.stack(out).view(self.n_agents, self.n_dest, self.k)

    def update(self, a, batch, warm=None, warm_margin=0.05):
        """warm: [n_dest] table path of agent a (E039): hinge keeps its actor score above the others' by warm_margin."""
        own = torch.as_tensor(np.stack([b[0] for b in batch]), dtype=torch.float32)
        B = len(batch)
        if self.needs_all_obs:
            allo = torch.as_tensor(np.stack([b[1] for b in batch]), dtype=torch.float32).view(
                B, self.n_agents, -1)
        if self.gnn is not None:
            enc = [self.gnn_norm(e) for e in self.gnn.process_batch([allo[:, j] for j in range(self.n_agents)])]
            actor_in = enc[a]
            critic_in = (torch.cat([e.detach() for e in enc], 1) if self.central
                         else enc[a].detach())
        else:
            actor_in = own
            critic_in = allo.reshape(B, -1) if self.central else own
        idx = torch.as_tensor([b[2] * self.k + b[3] for b in batch])
        r = torch.as_tensor([b[4] for b in batch], dtype=torch.float32)
        critic, actor = self.critics[a], self.actors[a]
        q = critic.decision_values(critic_in).gather(1, idx.unsqueeze(1)).squeeze(1)
        c_loss = ((q - r) ** 2).mean()
        self.c_opt[a].zero_grad(); c_loss.backward(); self.c_opt[a].step()
        # actor: as MADDPG.learn with actor_mode st_onehot and the factored critic
        soft = actor(actor_in)
        blocks = soft.view(B, self.n_dest, self.k)
        hard = torch.zeros_like(blocks).scatter_(2, blocks.argmax(2, keepdim=True), 1.0).view_as(soft)
        act = hard + soft - soft.detach()
        a_loss = -critic(critic_in, act).mean()
        if self.entropy > 0:
            a_loss = a_loss - self.entropy * -(blocks * blocks.clamp_min(1e-12).log()).sum(-1).mean()
        if warm is not None:   # E039: other paths at least warm_margin below the table path
            qt = blocks.gather(2, warm.view(1, -1, 1).expand(B, -1, 1))
            a_loss = a_loss + torch.relu(blocks - qt + warm_margin).sum(2).mean()
        self.a_opt[a].zero_grad()
        if self.gnn is not None and not self.gnn_stable:
            self.g_opt.zero_grad()
        a_loss.backward()
        self.a_opt[a].step()
        if self.gnn is not None:
            if self.gnn_stable:
                self._g_pending += 1      # accumulated; stepped once per round (step_gnn)
            else:
                self.g_opt.step()
        return c_loss.item()

    def warm_update(self, a, obs, warm, warm_margin=0.05):
        """E039: hinge-only actor step from observations alone, so agents whose own replay buffer is still below
        the batch size (low-traffic PEs) are anchored on the table too. Needs no rewards; no GNN."""
        assert self.gnn is None, "--warm-table does not support --gnn"
        blocks = self.actors[a](torch.as_tensor(np.stack(obs), dtype=torch.float32)).view(len(obs), self.n_dest, self.k)
        qt = blocks.gather(2, warm.view(1, -1, 1).expand(len(obs), -1, 1))
        loss = torch.relu(blocks - qt + warm_margin).sum(2).mean()
        self.a_opt[a].zero_grad(); loss.backward(); self.a_opt[a].step()

    def step_gnn(self):
        """Stable GNN: one step on the gradient averaged over this round's agents."""
        if self.gnn is not None and self.gnn_stable and self._g_pending:
            for p in list(self.gnn.parameters()) + list(self.gnn_norm.parameters()):
                if p.grad is not None:
                    p.grad /= self._g_pending
            self.g_opt.step()
            self.g_opt.zero_grad()
            self._g_pending = 0

    def gnn_health(self, all_obs):
        """Encoding spread, zero share and mean top path probability (saturation)."""
        enc = self.encode(all_obs)
        sc = self.scores(all_obs)
        return float(enc.std()), float((enc == 0).float().mean()), float(sc.max(-1).values.mean())

    def state_dict(self):
        sd = {'actors': [x.state_dict() for x in self.actors],
              'critics': [x.state_dict() for x in self.critics]}
        if self.gnn is not None:
            sd['gnn'] = self.gnn.state_dict()
            sd['gnn_norm'] = self.gnn_norm.state_dict()
        return sd

    def load_state_dict(self, sd):
        for x, d in zip(self.actors, sd['actors']):
            x.load_state_dict(d)
        for x, d in zip(self.critics, sd['critics']):
            x.load_state_dict(d)
        if self.gnn is not None:
            self.gnn.load_state_dict(sd['gnn'])
            if 'gnn_norm' in sd:
                self.gnn_norm.load_state_dict(sd['gnn_norm'])


class Policy:
    """What _attack_episodes needs from an agent object, for evaluation."""

    def __init__(self, score, n_agents, n_dest, k, eps=0.0):
        self.score, self.n_agents, self.n_dest, self.k = score, n_agents, n_dest, k
        self.shuffle_slots = None   # set: path telemetry from a random earlier step
        self.shuffle_neighbours = False   # GNN: other agents' observations from a random earlier step
        self._past = []
        self._rng = np.random.default_rng(0)   # own stream: failures and traffic unchanged
        self.n_actions = n_dest * k
        self.agents = [None] * n_agents
        self.eps = eps
        self.sp_only = False        # DRL-OR-style SP pretraining: behaviour policy = shortest path (k=0)
        self.fallback_margin = None  # DRL-OR-style safe fallback: leave k=0 only if Q gain > margin
        self.qsum = None             # zeros [agents, dest, k]: accumulates Q for the table export
        self.qn = 0
        self.dev = np.zeros(3)       # decisions, argmax != k=0, fallback overrode argmax to k=0 (reset per eval condition)
        self.pretrain_table = None   # [agents, dest]: E030 warm start, behaviour during sp_only instead of k=0
        self.lie = None              # E035 telemetry lie: lure | repel | margin | random (path_util slots only)
        self.lie_slots, self.lie_eps, self.grad_score = None, 0.3, None
        self.lie_stats = np.zeros(3)  # decisions, flipped by the lie, zero-gradient (margin masking check)
        self.collect = None          # E038: list; choose_action appends the path_util slots of the unattacked rollout
        self.lie_lo = self.lie_hi = None   # E038: [agents, obs] per-slot bounds of the realised range (lies clamped to it)

    def _apply_lie(self, cur):
        """Rewrite the path telemetry of [A, obs]; same threat model as attack_framework (A004)."""
        sl, K = self.lie_slots, self.k
        s0, end = sl[0], sl[-1] + 1
        with torch.no_grad():
            choice = self.score(cur).numpy().argmax(2)
        adv = cur.copy()
        if self.lie == 'random':     # budget-matched control: same step size, no aim
            step = self.lie_eps * self._rng.choice([-1.0, 1.0], size=(self.n_agents, len(sl)))
            adv[:, sl] = np.clip(cur[:, sl] + step, 0.0, 1.0)
            if self.lie_lo is not None:   # E038 in-range control: uniform inside the realised range
                lo, hi = self.lie_lo[:, sl], self.lie_hi[:, sl]
                adv[:, sl] = lo + self._rng.random(lo.shape).astype(np.float32) * (hi - lo)
        elif self.lie == 'margin':   # one-step: shrink the gap between best and second-best path
            with torch.enable_grad():   # evaluation runs under no_grad
                x = torch.tensor(cur, requires_grad=True)
                top = self.grad_score(x).topk(2, dim=2).values
                g = torch.autograd.grad((top[:, :, 0] - top[:, :, 1]).sum(), x)[0].numpy()[:, sl]
            adv[:, sl] = np.clip(cur[:, sl] - self.lie_eps * np.sign(g), 0.0, 1.0)
            self.lie_stats[2] += (g == 0).sum() / len(sl) * self.n_dest
        else:
            for a in range(self.n_agents):
                for d in range(self.n_dest):
                    idx = [s for s in range(s0 + d * K, s0 + (d + 1) * K) if s < end]
                    if not idx:          # destinations past the truncated tail have no slots
                        continue
                    if self.lie == 'lure':   # most congested path shows 0, the others 1
                        worst = idx[int(np.argmax(cur[a, idx]))]
                        adv[a, idx] = 1.0
                        adv[a, worst] = 0.0
                    else:                    # repel: the chosen path shows 1, the others 0
                        adv[a, idx] = 0.0
                        chosen = s0 + d * K + int(choice[a, d])
                        if chosen < end:
                            adv[a, chosen] = 1.0
        if self.lie_lo is not None:   # E038: no lied value outside the realised range of this slot
            adv[:, sl] = np.clip(adv[:, sl], self.lie_lo[:, sl], self.lie_hi[:, sl])
        with torch.no_grad():
            after = self.score(adv).numpy().argmax(2)
        self.lie_stats[:2] += (choice.size, (after != choice).sum())
        return adv

    def choose_action(self, states):
        if self.collect is not None:
            self.collect.append(np.asarray(states, dtype=np.float32)[:, self.lie_slots].copy())
        if self.lie:
            states = self._apply_lie(np.asarray(states, dtype=np.float32))
        if self.shuffle_neighbours:
            cur = np.asarray(states, dtype=np.float32)
            self._past.append(cur.copy())
            q = self.score(cur, others=self._past[self._rng.integers(len(self._past))]).numpy()
            return self._to_actions(q)
        if self.shuffle_slots is not None:
            # Telemetry ablation: each agent reads the per-path utilisation of a random
            # earlier step of the episode (realistic values, no link to the present).
            sl = self.shuffle_slots
            cur = np.asarray(states, dtype=np.float32)
            self._past.append(cur[:, sl].copy())
            states = cur.copy()
            for a in range(self.n_agents):
                states[a, sl] = self._past[self._rng.integers(len(self._past))][a]
        with torch.no_grad():
            q = self.score(np.asarray(states, dtype=np.float32)).numpy()
        return self._to_actions(q)

    def _to_actions(self, q):
        if self.qsum is not None:
            self.qsum += q
            self.qn += 1
        choice = q.argmax(2)                                          # [agents, dest]
        self.dev += (choice.size, (choice != 0).sum(), 0)
        if self.fallback_margin is not None:
            gain = q.max(2) - q[:, :, 0]
            kept = np.where(gain > self.fallback_margin, choice, 0)
            self.dev[2] += (kept != choice).sum()
            choice = kept
        if self.sp_only:
            choice = np.zeros_like(choice) if self.pretrain_table is None else self.pretrain_table
        elif self.eps > 0:
            explore = np.random.rand(*choice.shape) < self.eps
            choice = np.where(explore, np.random.randint(self.k, size=choice.shape), choice)
        out = []
        for a in range(self.n_agents):
            v = np.zeros(self.n_actions, dtype=np.float32)
            v[np.arange(self.n_dest) * self.k + choice[a]] = 1.0
            out.append(v)
        return out


def score_decisions(log):
    """Least-loaded share on contested applied decisions (as tools/flow_choice_check.py)."""
    hit, chance, regret = [], [], []
    for d in log:
        u = np.asarray(d['utils'])
        if d['n_distinct'] < 2 or u.max() - u.min() <= 1e-9 or d['k'] >= len(u):
            continue
        lo = u.min()
        hit.append(float(u[d['k']] <= lo + 1e-9))
        chance.append(float((u <= lo + 1e-9).sum()) / len(u))
        regret.append(float(u[d['k']] - lo))
    if not hit:
        return {}
    return {'least_loaded': float(np.mean(hit)), 'chance': float(np.mean(chance)),
            'regret': float(np.mean(regret)), 'contested': len(hit)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--episodes', type=int, default=750, help='MADDPG pilots: 150 epochs x 5')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--updates', type=int, default=50, help='gradient steps per episode')
    ap.add_argument('--eps-start', type=float, default=1.0)
    ap.add_argument('--eps-end', type=float, default=0.05)
    ap.add_argument('--eps-episodes', type=int, default=250, help='MADDPG pilots: 50 epochs')
    ap.add_argument('--eval-episodes', type=int, default=20)
    ap.add_argument('--eval-failures', default='0,2,4,6,8')
    ap.add_argument('--eval-stale', default='0', help='telemetry ages to evaluate, e.g. 0,2,4')
    ap.add_argument('--eval-only', action='store_true', help='load qnet_seed<seed>.pt from --out')
    ap.add_argument('--eval-shuffle', choices=['path', 'all', 'neighbours'], default=None,
                    help='ablation: path utilisation (path) or the whole observation (all) '
                         'from a random earlier step')
    ap.add_argument('--export-tables', action='store_true',
                    help='--eval-only: per failure count, write the static table argmax_k mean_t Q (observation averaged '
                         'over held-out episodes, seed EVAL_SEED+1000) as table_<prefix>_<tag>_fail<n>.json for TABLE_FILE')
    ap.add_argument('--credit', choices=['flow', 'step', 'step-live', 'diff'], default='flow')
    ap.add_argument('--gamma', type=float, default=0.95, help='--credit step and step-live only')
    ap.add_argument('--tau', type=float, default=0.005, help='--credit step: target update')
    ap.add_argument('--train-failures', default='0', help='e.g. 0,2,4,6,8: drawn per episode')
    ap.add_argument('--train-random-hotspot', action='store_true')
    ap.add_argument('--eval-tag', default=None, help='--eval-only: output <prefix>_seed<s>_<tag>.json')
    ap.add_argument('--eval-rules', default=None,
                    help="also roll out these rules on the same paired episodes, e.g. 'random+flow,greedy' "
                         "(run_eval labels); stored in eval[<cell>]['rules'] (D34/P3)")
    ap.add_argument('--sp-pretrain', type=int, default=0,
                    help='DRL-OR-style: first N episodes follow shortest path (k=0) while Q regresses outcomes; '
                         'epsilon decay starts after')
    ap.add_argument('--fallback-margin', type=float, default=None,
                    help='DRL-OR-style safe fallback: use k=0 unless Q(best)-Q(k=0) > margin (train and eval)')
    ap.add_argument('--warm-table', default=None,
                    help='E030 (DQN), E039 (--learner ac, hinge on actor scores): during --sp-pretrain follow this table JSON instead of k=0 and add a hinge loss '
                         'that makes its path the argmax for every (agent, dest)')
    ap.add_argument('--warm-margin', type=float, default=0.05, help='--warm-table: hinge margin on Q')
    ap.add_argument('--track-every', type=int, default=0,
                    help='E030: every N episodes (and at the end of pretraining) evaluate greedily at n=0 and store '
                         'PDR + the argmax mean-Q table in result["track"]; RNG state restored afterwards')
    ap.add_argument('--track-episodes', type=int, default=5)
    ap.add_argument('--eval-lie', choices=['lure', 'repel', 'margin', 'random'], default=None,
                    help='E035: lie in the path telemetry at evaluation (utilisation-only threat model, all agents)')
    ap.add_argument('--lie-range', default=None,
                    help='E038: "lo,hi" percentiles; lies are clamped per (agent, slot) to this range of the unattacked '
                         'rollout of the same checkpoint, n and eval seed (random lie: uniform inside it)')
    ap.add_argument('--lie-eps', type=float, default=0.3, help='--eval-lie margin|random: per-slot budget')
    ap.add_argument('--learner', choices=['dqn', 'ac'], default='dqn')
    ap.add_argument('--critic', choices=['local', 'central'], default='local', help='--learner ac')
    ap.add_argument('--entropy', type=float, default=0.01, help='--learner ac (pilot 4: 0.01)')
    ap.add_argument('--duelling', action='store_true', help='--learner ac: per-destination duelling critic')
    ap.add_argument('--gnn', action='store_true', help='--learner ac: GNN encoder before the actors')
    ap.add_argument('--gnn-stable', action='store_true', help='--gnn: LayerNorm, averaged step, lr/10')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(2)

    runner = StandaloneExperimentRunner(args.config, 0, args.out)
    cfg = runner.config
    ae = cfg.get('attack_eval', {})
    train_load = float(cfg['training'].get('offered_load_factor', 2.0))
    eval_load = float(ae.get('offered_load_factor', 2.0))
    T = cfg['training']['timesteps_per_episode']
    env = runner._make_attack_env(ae.get('hotspot') or None)
    eng = env.engine
    assert eng.pin_paths_default, "per-decision credit needs traffic.pin_paths_per_flow"
    hosts, tr = eng.get_all_hosts(), eng.trainable_host_indices
    A, nd = len(tr), eng.n_destinations
    K = eng.n_actions // nd
    agent_of = {hosts[i]: a for a, i in enumerate(tr)}
    dst_idx = {d: j for j, d in enumerate(eng.topology.access_nodes)}

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    eye = torch.eye(A)
    if args.learner == 'ac':
        assert args.credit == 'flow' or (args.credit == 'step-live' and args.gamma == 0), \
            "--learner ac implements per-decision credit: flow, or step-live with --gamma 0"
        nets = next(v for v in cfg['variants'] if v['name'] == 'LC-Simple')   # pilots' learning rates
        gnn_adj, gnn_relay = None, 0
        if args.gnn:   # as StandaloneExperimentRunner._make_variant: full graph, switches relay
            agents_h = [hosts[i] for i in tr]
            order = agents_h + [h for h in hosts if h not in set(agents_h)]
            pos = {h: i for i, h in enumerate(order)}
            gnn_adj = [[pos[nb] for nb in eng.topology.get_neighbors(h) if nb in pos] for h in order]
            gnn_relay = len(order) - A
        ac = ActorCritic(A, eng.state_dims, nd, K, args.critic, float(nets.get('alpha', 3e-4)),
                         float(nets.get('beta', 3e-4)), args.entropy, duelling=args.duelling,
                         gnn_adjacency=gnn_adj, gnn_n_relay=gnn_relay, gnn_stable=args.gnn_stable)
        pol = Policy(ac.scores, A, nd, K)
        pol.grad_score = lambda st: torch.stack([ac.actors[a](st[a]) for a in range(A)]).view(A, pol.n_dest, K)
        prefix = (f"ac_{args.critic}" + ('_duel' if args.duelling else '')
                  + (('_gnns' if args.gnn_stable else '_gnn') if args.gnn else ''))
        ckpt = f'{prefix}_seed{args.seed}.pt'
        bufs = [deque(maxlen=20_000) for _ in range(A)]   # (obs, central obs, dest, path, reward)
    else:
        q = QNet(eng.state_dims, A, nd, K)
        opt = torch.optim.Adam(q.parameters(), lr=args.lr)
        pol = Policy(lambda st: q(torch.cat([torch.as_tensor(st), eye], 1)), A, nd, K)
        pol.fallback_margin = args.fallback_margin
        pol.grad_score = lambda st: q(torch.cat([st, eye], 1))
        q_target = copy.deepcopy(q)
        prefix, ckpt = 'idqn', f'qnet_seed{args.seed}.pt'
        bufs = None
    buf = deque(maxlen=200_000)   # flow: (state, agent, dest, path, reward)
    #                               step: (state, agent, paths[nd], reward, next state, done)
    reward_cfg = cfg.get('reward', {})
    agent_hosts = [hosts[i] for i in tr]
    train_failures = [int(x) for x in args.train_failures.split(',')]
    warm_t = None
    if args.warm_table:
        assert args.credit in ('flow', 'diff') and args.sp_pretrain > 0, "--warm-table needs flow/diff credit and --sp-pretrain N"
        wt = json.load(open(args.warm_table))
        pol.pretrain_table = np.array([[int(wt[str(a)][str(d)]) for d in range(nd)] for a in range(A)])
        warm_t = torch.as_tensor(pol.pretrain_table)
    warm_obs = [deque(maxlen=20_000) for _ in range(A)] if (warm_t is not None and bufs is not None) else None
    track = []

    def run_track(ep):
        """Greedy n=0 snapshot mid-training; the training RNG stream is left untouched."""
        rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
        behaviour = pol.eps, pol.sp_only
        pol.eps, pol.sp_only = 0.0, False
        pol.qsum, pol.qn = np.zeros((A, nd, K)), 0
        random.seed(EVAL_SEED); np.random.seed(EVAL_SEED); torch.manual_seed(EVAL_SEED)
        eng.topology.restore_intact()
        res = runner._attack_episodes(pol, env, args.track_episodes, T, attack=False,
                                      offered_load_factor=eval_load, n_link_failures=0, stale_steps=0)
        tab = pol.qsum.argmax(2)
        pol.qsum = None
        pol.eps, pol.sp_only = behaviour
        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
        agree = None if pol.pretrain_table is None else float((tab == pol.pretrain_table).mean())
        track.append({'episode': ep, 'pdr': res['mean_end_to_end_pdr'], 'table_agree': agree, 'table': tab.tolist()})
        print(f"[TRACK] ep {ep:4d}  PDR={res['mean_end_to_end_pdr']:6.2f}  table agree={agree}", flush=True)

    history, t0 = [], time.time()
    tag = f'seed{args.seed}'
    access = list(eng.topology.access_nodes)
    sites = sorted({h[2:] for h in access if h.startswith('BS') and 'MECS' + h[2:] in access})
    cs_nodes = [h for h in access if h.startswith('CS')]
    eval_hot = (list(eng._skew_hot_srcs), list(eng._skew_hot_dsts))
    if args.eval_only:
        (ac if args.learner == 'ac' else q).load_state_dict(torch.load(os.path.join(args.out, ckpt)))
        args.episodes = 0

    for ep in range(args.episodes):
        pol.sp_only = ep < args.sp_pretrain
        e = max(0, ep - args.sp_pretrain)
        pol.eps = max(args.eps_end, args.eps_start
                      - (args.eps_start - args.eps_end) * e / max(1, args.eps_episodes))
        eng.topology.restore_intact()
        if args.train_random_hotspot:
            hot = random.sample(sites, 4)
            eng._skew_hot_srcs = [f'BS{i}' for i in hot] + [f'MECS{i}' for i in hot]
            eng._skew_hot_dsts = random.sample(cs_nodes, 2)
        eng.reset_with_load(offered_load_factor=train_load)
        nf = random.choice(train_failures)
        if nf:
            runner._inject_failures(eng, nf)
            eng.topology.refresh_path_cache()
        eng.decision_log = []
        if args.credit == 'diff':
            eng._reset_blame()
        states = [eng.get_state(h) for h in hosts]
        seen = {}                                   # engine step -> agents' observations
        step_out = {}                               # step-live: engine step -> (agents' step rewards, next observations)
        rewards = []
        for t in range(T):
            t_states = [states[i] for i in tr]
            key_t = eng.time_step + 1
            seen[key_t] = t_states
            if warm_obs is not None and ep < args.sp_pretrain:   # E039: observations of every agent, every step
                for a_ in range(A):
                    warm_obs[a_].append(t_states[a_])
            acts = pol.choose_action(t_states)
            states, _, info = env.step(runner._build_full_actions(acts, eng.n_total_hosts, tr, eng.n_actions))
            if args.credit == 'step':
                r_agents = _credited_rewards(info, reward_cfg, agent_hosts,
                                             _shared_flow_reward(info, reward_cfg))
                for a in range(A):
                    buf.append((t_states[a], a, np.argmax(acts[a].reshape(nd, K), 1), r_agents[a],
                                states[tr[a]], float(t == T - 1)))
                rewards.append(float(np.mean(r_agents)))
            elif args.credit == 'step-live':
                step_out[key_t] = (_credited_rewards(info, reward_cfg, agent_hosts,
                                                     _shared_flow_reward(info, reward_cfg)),
                                   [states[i] for i in tr])
        for d in eng.decision_log:
            if args.credit == 'step':
                break
            if d['flow_id'] is None or d['step'] > T - TAIL_STEPS or d['host'] not in agent_of:
                continue
            dl, dr = eng.flow_outcomes.get(d['flow_id'], (0, 0))
            if dl + dr == 0:
                continue
            a = agent_of[d['host']]
            if args.credit == 'flow':
                r = dl / (dl + dr)
            elif args.credit == 'diff':     # E043: own delivered share minus blamed drops of others
                r = (dl - eng.blame_log.get(d['flow_id'], 0.0)) / (dl + dr)
            else:
                r = step_out[d['step']][0][a]
            if bufs is not None:
                central = np.concatenate(seen[d['step']]).astype(np.float16) if ac.needs_all_obs else None
                bufs[a].append((seen[d['step']][a], central, dst_idx[d['dst']], d['k'], r))
            else:
                buf.append((seen[d['step']][a], a, dst_idx[d['dst']], d['k'], r)
                           + ((step_out[d['step']][1][a],) if args.credit == 'step-live' else ()))
            rewards.append(r)
        stats = score_decisions(eng.decision_log)
        eng.decision_log = None
        blame = None
        if args.credit == 'diff':
            blame = dict(eng.blame_totals)
            eng.blame_log = None
        pdr = float(env.get_stats().get('end_to_end_pdr', 0.0))

        losses = []
        if bufs is not None:
            for _ in range(args.updates):
                for a in range(A):
                    if len(bufs[a]) >= args.batch:
                        losses.append(ac.update(a, random.sample(bufs[a], args.batch),
                                           warm_t[a] if warm_t is not None and ep < args.sp_pretrain else None,
                                           args.warm_margin))
                if warm_obs is not None and ep < args.sp_pretrain:
                    for a in range(A):
                        if len(warm_obs[a]) >= args.batch:
                            ac.warm_update(a, random.sample(warm_obs[a], args.batch), warm_t[a], args.warm_margin)
                ac.step_gnn()
        elif len(buf) >= args.batch:
            for _ in range(args.updates):
                batch = random.sample(buf, args.batch)
                s = torch.as_tensor(np.stack([b[0] for b in batch]), dtype=torch.float32)
                a = torch.as_tensor([b[1] for b in batch])
                x = torch.cat([s, eye[a]], 1)
                r = torch.as_tensor([b[3 if args.credit == 'step' else 4] for b in batch],
                                    dtype=torch.float32)
                if args.credit != 'step':
                    qa = q(x)
                    qd = qa[torch.arange(args.batch), [b[2] for b in batch], [b[3] for b in batch]]
                    y = r
                    if args.credit == 'step-live' and args.gamma > 0:
                        s2 = torch.as_tensor(np.stack([b[5] for b in batch]), dtype=torch.float32)
                        with torch.no_grad():
                            nxt = q_target(torch.cat([s2, eye[a]], 1)).max(2).values       # [B, nd]
                        y = r + args.gamma * nxt[torch.arange(args.batch), [b[2] for b in batch]]
                    loss = ((qd - y) ** 2).mean()
                    if warm_t is not None and ep < args.sp_pretrain:
                        # other paths at least warm_margin below the table path (table term itself: a constant)
                        qt = qa.gather(2, warm_t[a].unsqueeze(2))
                        loss = loss + torch.relu(qa - qt + args.warm_margin).sum(2).mean()
                else:
                    paths = torch.as_tensor(np.stack([b[2] for b in batch]))           # [B, nd]
                    qd = q(x).gather(2, paths.unsqueeze(2)).squeeze(2)                 # [B, nd]
                    s2 = torch.as_tensor(np.stack([b[4] for b in batch]), dtype=torch.float32)
                    done = torch.as_tensor([b[5] for b in batch], dtype=torch.float32)
                    with torch.no_grad():
                        nxt = q_target(torch.cat([s2, eye[a]], 1)).max(2).values   # [B, nd]
                    y = r.unsqueeze(1) + args.gamma * (1 - done).unsqueeze(1) * nxt
                    loss = ((qd - y) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
                if args.credit == 'step' or (args.credit == 'step-live' and args.gamma > 0):
                    with torch.no_grad():
                        for pt, p in zip(q_target.parameters(), q.parameters()):
                            pt.mul_(1 - args.tau).add_(args.tau * p)
        history.append({'episode': ep, 'eps': pol.eps, 'pdr': pdr, 'train_failures': nf,
                        'flow_reward': float(np.mean(rewards)) if rewards else None,
                        'loss': float(np.mean(losses)) if losses else None,
                        'n_rewards': len(rewards), **stats,
                        **({'blame': blame} if blame is not None else {})})
        if ep % 25 == 0 and bufs is not None and ac.gnn is not None:
            g = ac.gnn_health(np.stack(t_states))
            history[-1]['gnn_health'] = g
            print(f"[GNN] ep {ep:4d}  encoding std={g[0]:.3f}  zero share={100 * g[1]:4.1f}%  "
                  f"mean top path probability={g[2]:.3f}", flush=True)
        if ep % 25 == 0 or ep == args.episodes - 1:
            print(f"[{prefix.upper()}] ep {ep:4d}  eps={pol.eps:.2f}  PDR={pdr:6.2f}  "
                  f"flow reward={history[-1]['flow_reward'] or 0:.3f}  "
                  f"least-loaded={100 * stats.get('least_loaded', 0):5.1f}% "
                  f"(chance {100 * stats.get('chance', 0):4.1f}%)  "
                  f"loss={history[-1]['loss'] or 0:.4f}  "
                  f"buffer={sum(map(len, bufs)) if bufs is not None else len(buf)}  {time.time() - t0:6.0f}s",
                  flush=True)
        if args.track_every and (ep + 1 == args.sp_pretrain or (ep + 1) % args.track_every == 0):
            run_track(ep)
    if not args.eval_only:
        torch.save((ac if args.learner == 'ac' else q).state_dict(), os.path.join(args.out, ckpt))

    # evaluation: greedy policy, as tools/run_eval.sh (PDR) and flow_choice_check.py (choices)
    eng._skew_hot_srcs, eng._skew_hot_dsts = list(eval_hot[0]), list(eval_hot[1])
    pol.eps, pol.sp_only = 0.0, False
    result = {'config': args.config, 'seed': args.seed, 'credit': args.credit,
              'gamma': args.gamma if args.credit not in ('flow', 'diff') else 0.0,
              'learner': args.learner, 'critic': args.critic if args.learner == 'ac' else None,
              'train_random_hotspot': args.train_random_hotspot,
              'sp_pretrain': args.sp_pretrain, 'fallback_margin': args.fallback_margin,
              'eval_hotspot': {'hot_srcs': eval_hot[0], 'hot_dsts': eval_hot[1]},
              'train_failures': args.train_failures, 'train_load': train_load,
              'eval_load': eval_load, 'episodes': args.episodes, 'history': history, 'eval': {},
              'warm_table': args.warm_table, 'track': track,
              'eval_lie': args.eval_lie, 'lie_eps': args.lie_eps if args.eval_lie else None,
              'lie_range': args.lie_range}
    if args.eval_lie:
        assert not args.gnn, "--eval-lie: the GNN encoder path is not implemented"
        pol.lie, pol.lie_eps, pol.lie_slots = args.eval_lie, args.lie_eps, eng.path_util_slots
    if args.lie_range:
        assert args.eval_lie and args.eval_only, "--lie-range needs --eval-lie and --eval-only"
        pct = [float(x) for x in args.lie_range.split(',')]
        assert len(pct) == 2 and 0 <= pct[0] < pct[1] <= 100, "--lie-range lo,hi"
    suffix = (f'_shuffled_{args.eval_shuffle}' if args.eval_shuffle else '_eval') if args.eval_only else ''
    if args.eval_only and args.eval_tag:
        suffix = f'_{args.eval_tag}'
    out_json = os.path.join(args.out, f'{prefix}_{tag}{suffix}.json')
    if args.eval_shuffle == 'neighbours':
        assert args.learner == 'ac' and args.gnn, "neighbour shuffle needs the GNN actor"
        pol.shuffle_neighbours = True
    elif args.eval_shuffle:
        pol.shuffle_slots = (eng.path_util_slots if args.eval_shuffle == 'path'
                             else list(range(eng.state_dims)))
    for stale in (int(x) for x in args.eval_stale.split(',')):
        for nf in (int(x) for x in args.eval_failures.split(',')):
            random.seed(EVAL_SEED); np.random.seed(EVAL_SEED); torch.manual_seed(EVAL_SEED)
            if args.export_tables and not stale:
                keep, pol.shuffle_slots = pol.shuffle_slots, None
                random.seed(EVAL_SEED + 1000); np.random.seed(EVAL_SEED + 1000); torch.manual_seed(EVAL_SEED + 1000)
                pol.qsum, pol.qn = np.zeros((pol.n_agents, pol.n_dest, pol.k)), 0
                runner._attack_episodes(pol, env, args.eval_episodes, T, attack=False,
                                        offered_load_factor=eval_load, n_link_failures=nf, stale_steps=0)
                tab = pol.qsum.argmax(2)
                json.dump({str(a): {str(d): int(tab[a, d]) for d in range(pol.n_dest)} for a in range(pol.n_agents)},
                          open(os.path.join(args.out, f'table_{prefix}_{tag}_fail{nf}.json'), 'w'))
                pol.qsum, pol.shuffle_slots = None, keep
                random.seed(EVAL_SEED); np.random.seed(EVAL_SEED); torch.manual_seed(EVAL_SEED)
            if args.lie_range:   # E038: realised per-slot range from the unattacked rollout (same seeds as the base eval)
                keep_lie, pol.lie, pol.collect, pol.lie_lo, pol.lie_hi = pol.lie, None, [], None, None
                runner._attack_episodes(pol, env, args.eval_episodes, T, attack=False,
                                        offered_load_factor=eval_load, n_link_failures=nf, stale_steps=stale)
                arr = np.stack(pol.collect)                       # [steps, agents, slots]
                sl = pol.lie_slots
                pol.lie_lo = np.zeros((pol.n_agents, eng.state_dims), np.float32)
                pol.lie_hi = np.ones_like(pol.lie_lo)
                pol.lie_lo[:, sl] = np.percentile(arr, pct[0], axis=0)
                pol.lie_hi[:, sl] = np.percentile(arr, pct[1], axis=0)
                pol.lie, pol.collect = keep_lie, None
                random.seed(EVAL_SEED); np.random.seed(EVAL_SEED); torch.manual_seed(EVAL_SEED)
            pol.dev[:] = 0
            pol.lie_stats[:] = 0
            pol._past = []   # NB: kept across the episodes of one condition, so 'earlier' spans them
            eng.decision_log = []
            res = runner._attack_episodes(pol, env, args.eval_episodes, T, attack=False,
                                          offered_load_factor=eval_load, n_link_failures=nf,
                                          stale_steps=stale)
            stats = score_decisions(eng.decision_log)
            eng.decision_log = None
            key = f'fail{nf}' + (f'_stale{stale}' if stale else '')
            nd = max(pol.dev[0], 1)
            stats['argmax_off_sp'] = float(pol.dev[1] / nd)       # share of decisions whose argmax leaves k=0
            stats['fallback_override'] = float(pol.dev[2] / nd)   # share the margin fallback reset to k=0
            if args.lie_range:
                stats['lie_width'] = float((pol.lie_hi - pol.lie_lo)[:, pol.lie_slots].mean())
            if args.eval_lie:
                stats['lie_flip'] = float(pol.lie_stats[1] / max(pol.lie_stats[0], 1))
                stats['lie_zero_grad'] = float(pol.lie_stats[2] / max(pol.lie_stats[0], 1))
            result['eval'][key] = {'pdr': res['mean_end_to_end_pdr'], **stats,
                                   'pdr_series': res.get('pdr_series')}   # per-episode, for paired CIs (A050, D32)
            if args.eval_rules:   # D34/P3: rules on the same paired episodes, in this pipeline
                result['eval'][key]['rules'] = {}
                for label in args.eval_rules.split(','):
                    rule, pin, rst = runner._parse_rule_spec(label)
                    random.seed(EVAL_SEED); np.random.seed(EVAL_SEED); torch.manual_seed(EVAL_SEED)
                    rr = runner._attack_episodes(pol, env, args.eval_episodes, T, attack=False,
                                                 offered_load_factor=eval_load, n_link_failures=nf,
                                                 routing_rule=rule, pin_per_flow=pin, stale_steps=rst or stale)
                    result['eval'][key]['rules'][label] = {'pdr': rr['mean_end_to_end_pdr'],
                                                           'pdr_series': rr.get('pdr_series')}
                    print(f"[EVAL] {key} rule {label}: PDR={rr['mean_end_to_end_pdr']:6.2f}", flush=True)
            print(f"[EVAL] {key}: PDR={res['mean_end_to_end_pdr']:6.2f}  "
                  f"least-loaded={100 * stats.get('least_loaded', 0):5.1f}% "
                  f"(chance {100 * stats.get('chance', 0):4.1f}%)  regret={stats.get('regret', 0):.3f}  "
                  f"off-SP={100 * stats['argmax_off_sp']:4.1f}% fallback={100 * stats['fallback_override']:4.1f}%",
                  flush=True)
            json.dump(result, open(out_json, 'w'), indent=1)
    print(f"[{prefix.upper()}] done", flush=True)


if __name__ == '__main__':
    main()
