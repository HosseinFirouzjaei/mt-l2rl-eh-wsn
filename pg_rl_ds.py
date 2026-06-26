"""
pg_rl_ds.py
===========

PPO agent with DeepSets architecture for the EH-WSN problem.

This is the matched baseline for MT-L2RL -- same architecture, same
permutation invariance, but no cross-task transfer: the agent is reinitialized
from scratch on every task. Used so that comparisons between methods isolate
the *transfer mechanism* rather than the architecture.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from deepsets_nets import (
    state_to_node_set_torch,
    DeepSetsFeatureExtractor, DeepSetsPolicyHead, DeepSetsCritic,
    transform_action,
)


class DSPPOAgent:
    def __init__(self, env, hidden=64,
                 lr_actor=3.0e-4, lr_critic=1.0e-3,
                 gamma=0.99, gae_lambda=0.95,
                 clip_eps=0.2, value_clip_eps=0.2,
                 ent_coef=1.0e-3, vf_coef=0.5, max_grad_norm=0.5,
                 epochs_per_update=10, minibatch_size=64,
                 device="cpu", seed=0):
        torch.manual_seed(seed); np.random.seed(seed)
        self.env = env
        self.N = env.N
        self.S_d = env.S_d
        self.A_d = env.A_d
        self.P_0 = env.P_0
        self.device = torch.device(device)

        self.feature = DeepSetsFeatureExtractor(hidden=hidden).to(self.device)
        self.head = DeepSetsPolicyHead(hidden=hidden).to(self.device)
        self.critic = DeepSetsCritic(hidden=hidden).to(self.device)

        actor_params = list(self.feature.parameters()) + list(self.head.parameters())
        self.actor_optim = optim.Adam(actor_params, lr=lr_actor)
        self.critic_optim = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.gamma = gamma; self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps; self.value_clip_eps = value_clip_eps
        self.ent_coef = ent_coef; self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.epochs_per_update = epochs_per_update
        self.minibatch_size = minibatch_size

    def _policy(self, state_t):
        """state_t: (B, S_d) -> Normal distribution over raw u."""
        nodes = state_to_node_set_torch(state_t, self.N)
        z_per_node, z_global = self.feature(nodes)
        mu, log_std = self.head(z_per_node, z_global, self.N)
        std = torch.exp(log_std)
        return Normal(mu, std), z_global

    @torch.no_grad()
    def act(self, state_np, deterministic=False):
        s = torch.as_tensor(state_np, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
        dist, _ = self._policy(s)
        u = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(u).sum(-1)
        action = transform_action(u, self.P_0, self.N)
        return action.squeeze(0).cpu().numpy(), u.squeeze(0).cpu().numpy(), log_prob.item()

    @torch.no_grad()
    def value(self, state_np):
        s = torch.as_tensor(state_np, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
        _, z_global = self._policy(s)
        return self.critic(z_global).item()

    def collect_rollout(self, n_steps):
        states = np.zeros((n_steps, self.S_d), dtype=np.float32)
        actions_u = np.zeros((n_steps, self.A_d), dtype=np.float32)
        rewards = np.zeros(n_steps, dtype=np.float32)
        values = np.zeros(n_steps, dtype=np.float32)
        log_probs = np.zeros(n_steps, dtype=np.float32)
        s = self.env._state().copy()
        for t in range(n_steps):
            states[t] = s
            action_env, u, lp = self.act(s)
            actions_u[t] = u
            values[t] = self.value(s)
            log_probs[t] = lp
            s, r, _, _ = self.env.step(action_env)
            rewards[t] = r
        last_value = self.value(s)
        return states, actions_u, rewards, values, log_probs, last_value

    def compute_gae(self, rewards, values, last_value):
        n = len(rewards)
        adv = np.zeros(n, dtype=np.float32); last_gae = 0.0
        for t in reversed(range(n)):
            next_v = values[t + 1] if t + 1 < n else last_value
            delta = rewards[t] + self.gamma * next_v - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            adv[t] = last_gae
        return adv, adv + values

    def update(self, states, actions_u, log_probs_old, advantages, returns, values_old):
        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_u_t = torch.as_tensor(actions_u, dtype=torch.float32, device=self.device)
        lp_old_t = torch.as_tensor(log_probs_old, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1.0e-8)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        v_old_t = torch.as_tensor(values_old, dtype=torch.float32, device=self.device)

        n = states.shape[0]; idx_all = np.arange(n)
        for _ in range(self.epochs_per_update):
            np.random.shuffle(idx_all)
            for start in range(0, n, self.minibatch_size):
                idx = idx_all[start:start + self.minibatch_size]
                s_b = states_t[idx]; u_b = actions_u_t[idx]
                lp_old_b = lp_old_t[idx]
                adv_b = adv_t[idx]; ret_b = ret_t[idx]; v_old_b = v_old_t[idx]

                dist_b, z_global = self._policy(s_b)
                lp_new = dist_b.log_prob(u_b).sum(-1)
                ratio = torch.exp(lp_new - lp_old_b)
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_b
                actor_loss = -torch.min(surr1, surr2).mean()

                v_pred = self.critic(z_global)
                v_clipped = v_old_b + torch.clamp(v_pred - v_old_b,
                                                   -self.value_clip_eps,
                                                   self.value_clip_eps)
                v_loss_a = (v_pred - ret_b) ** 2
                v_loss_b = (v_clipped - ret_b) ** 2
                critic_loss = 0.5 * torch.max(v_loss_a, v_loss_b).mean()
                entropy = dist_b.entropy().sum(-1).mean()
                total = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy

                self.actor_optim.zero_grad(); self.critic_optim.zero_grad()
                total.backward()
                actor_params = list(self.feature.parameters()) + list(self.head.parameters())
                nn.utils.clip_grad_norm_(actor_params, self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.actor_optim.step(); self.critic_optim.step()

    def train(self, n_iterations, steps_per_iter=256, verbose=True):
        history = {"iter": [], "mean_reward": [], "mean_queue": []}
        for it in range(n_iterations):
            s_buf, u_buf, r_buf, v_buf, lp_buf, last_v = self.collect_rollout(steps_per_iter)
            adv, ret = self.compute_gae(r_buf, v_buf, last_v)
            self.update(s_buf, u_buf, lp_buf, adv, ret, v_buf)
            history["iter"].append(it)
            history["mean_reward"].append(float(r_buf.mean()))
            history["mean_queue"].append(float(s_buf[:, :self.N + 1].mean()))
            if verbose and (it % max(1, n_iterations // 10) == 0 or it == n_iterations - 1):
                print(f"  iter {it:3d}  R={r_buf.mean():+.4f}  "
                      f"q={s_buf[:, :self.N + 1].mean():.0f}")
        return history

    def evaluate(self, env, n_steps=500, deterministic=True):
        s = env.reset()
        out = {"reward": 0.0, "energy": 0.0, "harvest": 0.0,
               "q_history": [], "b_history": [], "e_per_slot": []}
        for _ in range(n_steps):
            a, _, _ = self.act(s, deterministic=deterministic)
            s, r, _, info = env.step(a)
            out["reward"] += r
            out["energy"] += info["energy_consumed"]
            out["harvest"] += info["energy_harvested"]
            out["q_history"].append(env.q.mean())
            out["b_history"].append(env.b.mean())
            out["e_per_slot"].append(info["energy_consumed"])
        return out
