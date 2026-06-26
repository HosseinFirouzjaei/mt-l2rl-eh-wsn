"""
mt_l2rl.py  --  Multi-Task Lifelong Reinforcement Learning agent (MT-L2RL).

A single network domain (fixed N) is exposed to a SEQUENCE of tasks that differ
in their traffic / channel / harvesting statistics. The agent solves them one at
a time, transferring knowledge forward through a single shared low-rank basis so
that each new task starts from a better point and converges faster than learning
from scratch.

ARCHITECTURE: DeepSets (permutation-invariant across the N+1 sensor nodes).
Shared across all tasks:
  - DeepSets feature extractor (phi + psi)
  - Policy head (per-node MLPs shared across nodes AND across tasks)
  - Critic
  - A single low-rank basis Xi and the sufficient statistics of the LASSO
    decomposition that produces each task's warm-start.

WARM-START (anchored low-rank residual).
  The carried-over (already-trained) policy head is kept as an ANCHOR, and the
  shared low-rank basis models only the task-to-task RESIDUAL:

        theta_warm = theta_carry + Xi v_prev

  The residual (a per-task adaptation delta) is small and low-rank by nature, so
  it is well captured by a rank-r basis. If the basis captures nothing (v -> 0)
  the warm-start gracefully falls back to full carry-over of the trained head;
  whenever consecutive tasks share adaptation structure, the residual prediction
  improves the starting point further. The warm-start residual is bounded to a
  small trust radius (a fraction of the carried-head norm): dormant in normal
  operation (the residual is tiny) but it prevents a rare pathological basis
  prediction from launching the policy into a queue-starving region.

  The sparse residual coefficients are recovered with a scale-robust weighted
  LASSO (column-normalized design, penalty tied to the target scale) so that the
  coefficients are properly identified rather than thresholded to zero.

BEST-POLICY KEEPING (training robustness).
  Local PPO adaptation is unconstrained (no anchor penalty), which adapts fast
  but can occasionally drift late in training into a degenerate queue-starving
  basin. The agent tracks the highest-reward iterate of each local adaptation
  and restores it at the end, using only the rollout rewards already collected
  (no extra environment interaction).

Authors: H. M. Firouzjaei, R. Scaciota, S. Samarakoon (IEEE PIMRC 2025).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from sklearn.linear_model import Lasso

from deepsets_nets import (
    state_to_node_set_torch,
    DeepSetsFeatureExtractor, DeepSetsPolicyHead, DeepSetsCritic,
    transform_action,
)


def _flat_params(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for p in module.parameters()])


def _set_flat_params(module: nn.Module, flat: torch.Tensor):
    idx = 0
    for p in module.parameters():
        n = p.numel()
        with torch.no_grad():
            p.copy_(flat[idx:idx + n].view_as(p))
        idx += n


def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class TaskBasis:
    """Single low-rank residual basis Xi (K_h x r) shared across every task in
    the domain, together with the running sufficient statistics of the LASSO
    decomposition. Empty until seeded by the first task."""

    def __init__(self, head_param_count, r):
        self.K_h = head_param_count
        self.r = r
        self.Xi = np.zeros((self.K_h, r))
        self.X_C = np.eye(r) * 1.0e-3
        self.Y_C = np.zeros((self.K_h, r))
        self.last_v = None          # carried residual coefficient
        self.task_count = 0
        self.initialized = False    # has the residual basis been seeded?


class MTL2RLAgent:
    def __init__(self, hidden=64, r=10,
                 mu_1=0.1, eta_a=0.1, eps_I=1.0e-4,
                 lr_actor=3.0e-4, lr_critic=1.0e-3,
                 gamma=0.99, gae_lambda=0.95,
                 clip_eps=0.2, value_clip_eps=0.2,
                 ent_coef=1.0e-3, vf_coef=0.5, max_grad_norm=0.5,
                 epochs_per_update=10, minibatch_size=64,
                 ws_trust=0.3,
                 device="cpu", seed=0):
        torch.manual_seed(seed); np.random.seed(seed)
        self.device = torch.device(device)
        self.hidden = hidden
        self.r = r
        self.mu_1 = mu_1; self.eta_a = eta_a; self.eps_I = eps_I
        self.seed = seed

        self.lr_actor = lr_actor; self.lr_critic = lr_critic
        self.gamma = gamma; self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps; self.value_clip_eps = value_clip_eps
        self.ent_coef = ent_coef; self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.epochs_per_update = epochs_per_update
        self.minibatch_size = minibatch_size
        # Trust radius (fraction of ||theta_carry||) bounding the warm-start
        # residual, so a basis prediction can never launch the policy far from
        # the stable carried-over head.
        self.ws_trust = ws_trust

        # SHARED networks across all tasks
        self.feature = DeepSetsFeatureExtractor(hidden=hidden).to(self.device)
        self.head = DeepSetsPolicyHead(hidden=hidden).to(self.device)
        self.critic = DeepSetsCritic(hidden=hidden).to(self.device)
        self.K_h = _count_params(self.head)

        # Single shared low-rank residual basis
        self.basis = TaskBasis(head_param_count=self.K_h, r=self.r)

    # ------------------------------------------------------------------
    # Head (theta) get / set
    # ------------------------------------------------------------------

    def _get_head_vartheta(self) -> np.ndarray:
        return _flat_params(self.head).cpu().numpy()

    def _set_head_vartheta(self, vartheta: np.ndarray):
        _set_flat_params(self.head, torch.as_tensor(vartheta, dtype=torch.float32,
                                                     device=self.device))

    # ------------------------------------------------------------------
    # Scale-robust weighted LASSO
    # ------------------------------------------------------------------

    def _weighted_lasso(self, target, design, weights_diag):
        """The weighted design is column-normalized and the L1 penalty is tied to
        the RMS of the weighted target, so the penalty is commensurate with the
        data term regardless of feature dimension / scale. This recovers the
        sparse coefficients instead of thresholding them all to zero."""
        A = np.sqrt(np.maximum(weights_diag, 1.0e-12))
        feats = A[:, None] * design
        targ = A * target
        col_norm = np.linalg.norm(feats, axis=0)
        keep = col_norm > 1.0e-12
        if not np.any(keep):
            return np.zeros(design.shape[1])
        feats_n = feats[:, keep] / col_norm[keep]
        n = len(targ)
        targ_rms = np.linalg.norm(targ) / np.sqrt(max(n, 1))
        alpha = self.mu_1 * targ_rms + 1.0e-12
        lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=20000, tol=1.0e-8)
        lasso.fit(feats_n, targ)
        coef = np.zeros(design.shape[1])
        coef[keep] = lasso.coef_ / col_norm[keep]   # undo column scaling
        return coef

    # ------------------------------------------------------------------
    # Diagonal Fisher of the shared head (autograd)
    # ------------------------------------------------------------------

    def _diagonal_fisher(self, env, n_steps=128):
        s = env._state().copy()
        fisher = np.zeros(self.K_h, dtype=np.float64)
        n = 0
        for _ in range(n_steps):
            self.head.zero_grad()
            s_t = torch.as_tensor(s, dtype=torch.float32,
                                   device=self.device).unsqueeze(0)
            with torch.no_grad():
                nodes = state_to_node_set_torch(s_t, env.N)
                z_per_node, z_global = self.feature(nodes)
            mu, log_std = self.head(z_per_node, z_global, env.N)
            std = torch.exp(log_std)
            dist = Normal(mu, std)
            with torch.no_grad():
                u = dist.sample()
            lp = dist.log_prob(u).sum()
            lp.backward()
            grads = []
            for p in self.head.parameters():
                grads.append(p.grad.detach().flatten() if p.grad is not None
                             else torch.zeros(p.numel(), device=self.device))
            g = torch.cat(grads).cpu().numpy()
            fisher += g ** 2
            n += 1
            with torch.no_grad():
                action = transform_action(u, env.P_0, env.N).squeeze(0).cpu().numpy()
            s, _, _, _ = env.step(action)
        return fisher / max(n, 1)

    # ------------------------------------------------------------------
    # Local PPO adaptation (with best-policy keeping)
    # ------------------------------------------------------------------

    def _local_ppo_train(self, env, n_iterations, steps_per_iter):
        actor_params = list(self.feature.parameters()) + list(self.head.parameters())
        actor_optim = optim.Adam(actor_params, lr=self.lr_actor)
        critic_optim = optim.Adam(self.critic.parameters(), lr=self.lr_critic)

        history = {"iter": [], "mean_reward": [], "mean_queue": []}

        # Best-policy keeping: track the highest-reward iterate and restore it at
        # the end, so a late PPO drift into a degenerate (queue-starving) basin is
        # never the policy we keep. Uses only already-collected rollout rewards.
        best_reward = -np.inf
        best_feat = best_head = best_critic = None

        for it in range(n_iterations):
            states = np.zeros((steps_per_iter, env.S_d), dtype=np.float32)
            actions_u = np.zeros((steps_per_iter, env.A_d), dtype=np.float32)
            rewards = np.zeros(steps_per_iter, dtype=np.float32)
            values = np.zeros(steps_per_iter, dtype=np.float32)
            log_probs = np.zeros(steps_per_iter, dtype=np.float32)

            s = env._state().copy()
            for t in range(steps_per_iter):
                states[t] = s
                s_t = torch.as_tensor(s, dtype=torch.float32,
                                       device=self.device).unsqueeze(0)
                with torch.no_grad():
                    nodes = state_to_node_set_torch(s_t, env.N)
                    z_per_node, z_global = self.feature(nodes)
                    mu, log_std = self.head(z_per_node, z_global, env.N)
                    std = torch.exp(log_std)
                    dist = Normal(mu, std)
                    u = dist.sample()
                    lp = dist.log_prob(u).sum(-1)
                    v = self.critic(z_global)
                    action = transform_action(u, env.P_0, env.N)
                actions_u[t] = u.squeeze(0).cpu().numpy()
                values[t] = v.item()
                log_probs[t] = lp.item()
                s, r, _, _ = env.step(action.squeeze(0).cpu().numpy())
                rewards[t] = r

            # snapshot this iterate (policy that generated the rollout) if best
            cur_reward = float(rewards.mean())
            if cur_reward > best_reward:
                best_reward = cur_reward
                best_feat = _flat_params(self.feature).clone()
                best_head = _flat_params(self.head).clone()
                best_critic = _flat_params(self.critic).clone()

            with torch.no_grad():
                s_t = torch.as_tensor(s, dtype=torch.float32,
                                       device=self.device).unsqueeze(0)
                nodes = state_to_node_set_torch(s_t, env.N)
                _, z_global = self.feature(nodes)
                last_v = self.critic(z_global).item()

            adv = np.zeros(steps_per_iter, dtype=np.float32); last_gae = 0.0
            for t in reversed(range(steps_per_iter)):
                next_v = values[t + 1] if t + 1 < steps_per_iter else last_v
                delta = rewards[t] + self.gamma * next_v - values[t]
                last_gae = delta + self.gamma * self.gae_lambda * last_gae
                adv[t] = last_gae
            returns = adv + values

            states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            actions_u_t = torch.as_tensor(actions_u, dtype=torch.float32, device=self.device)
            lp_old_t = torch.as_tensor(log_probs, dtype=torch.float32, device=self.device)
            adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1.0e-8)
            ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
            v_old_t = torch.as_tensor(values, dtype=torch.float32, device=self.device)

            idx_all = np.arange(steps_per_iter)
            for _ in range(self.epochs_per_update):
                np.random.shuffle(idx_all)
                for start in range(0, steps_per_iter, self.minibatch_size):
                    idx = idx_all[start:start + self.minibatch_size]
                    s_b = states_t[idx]; u_b = actions_u_t[idx]
                    lp_old_b = lp_old_t[idx]
                    adv_b = adv_t[idx]; ret_b = ret_t[idx]; v_old_b = v_old_t[idx]

                    nodes_b = state_to_node_set_torch(s_b, env.N)
                    z_per_node_b, z_global_b = self.feature(nodes_b)
                    mu_b, log_std_b = self.head(z_per_node_b, z_global_b, env.N)
                    std_b = torch.exp(log_std_b)
                    dist_b = Normal(mu_b, std_b)
                    lp_new = dist_b.log_prob(u_b).sum(-1)
                    ratio = torch.exp(lp_new - lp_old_b)
                    surr1 = ratio * adv_b
                    surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_b
                    actor_loss = -torch.min(surr1, surr2).mean()

                    v_pred = self.critic(z_global_b)
                    v_clipped = v_old_b + torch.clamp(v_pred - v_old_b,
                                                       -self.value_clip_eps,
                                                       self.value_clip_eps)
                    v_loss_a = (v_pred - ret_b) ** 2
                    v_loss_b = (v_clipped - ret_b) ** 2
                    critic_loss = 0.5 * torch.max(v_loss_a, v_loss_b).mean()
                    entropy = dist_b.entropy().sum(-1).mean()
                    total = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy

                    actor_optim.zero_grad(); critic_optim.zero_grad()
                    total.backward()
                    nn.utils.clip_grad_norm_(actor_params, self.max_grad_norm)
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    actor_optim.step(); critic_optim.step()

            history["iter"].append(it)
            history["mean_reward"].append(float(rewards.mean()))
            history["mean_queue"].append(float(states[:, :env.N + 1].mean()))

        # restore the best iterate seen during adaptation
        if best_feat is not None:
            _set_flat_params(self.feature, best_feat)
            _set_flat_params(self.head, best_head)
            _set_flat_params(self.critic, best_critic)

        return history

    # ------------------------------------------------------------------
    # One task: warm-start -> adapt -> update the shared basis
    # ------------------------------------------------------------------

    def process_task(self, env, n_local_iter=25, steps_per_iter=256, verbose=False):
        basis = self.basis

        # --- anchor on the carried-over head (= previous trained solution) ---
        theta_carry = self._get_head_vartheta().copy()

        # --- warm-start: anchor + low-rank residual prediction (trust-bounded) ---
        # Applies once a residual basis exists (i.e. from the 2nd task on). The
        # residual is bounded to a small fraction of ||theta_carry||: in normal
        # operation the residual is tiny and the bound is dormant, but it prevents
        # a rare pathological prediction from starting the policy in a bad region.
        # When no prediction exists the warm-start falls back to pure carry-over.
        if basis.initialized and basis.last_v is not None:
            residual_ws = basis.Xi @ basis.last_v
            r_norm = float(np.linalg.norm(residual_ws))
            max_norm = self.ws_trust * (float(np.linalg.norm(theta_carry)) + 1.0e-8)
            if r_norm > max_norm:
                residual_ws = residual_ws * (max_norm / r_norm)
            self._set_head_vartheta(theta_carry + residual_ws)

        # --- local PPO adaptation ---
        history = self._local_ppo_train(env, n_local_iter, steps_per_iter)

        # --- residual learned this task = trained head - anchor ---
        theta_trained = self._get_head_vartheta()
        residual = theta_trained - theta_carry

        fisher_diag = self._diagonal_fisher(env, n_steps=128)
        weights = fisher_diag + self.eps_I

        if not basis.initialized:
            # Seed the basis from this task's residual (rank-1 along the residual
            # direction + small orthogonal exploration directions).
            nrm = float(np.linalg.norm(residual))
            if nrm < 1.0e-8:
                v_j = np.zeros(self.r)
            else:
                Xi_new = np.zeros_like(basis.Xi)
                Xi_new[:, 0] = residual / nrm
                rng = np.random.default_rng(self.seed + 1)
                for c in range(1, self.r):
                    v_rand = rng.standard_normal(self.K_h)
                    for c_prev in range(c):
                        v_rand -= np.dot(v_rand, Xi_new[:, c_prev]) * Xi_new[:, c_prev]
                    nrm_c = np.linalg.norm(v_rand)
                    if nrm_c > 1.0e-8:
                        Xi_new[:, c] = v_rand / nrm_c * 0.01
                basis.Xi = Xi_new
                v_j = np.zeros(self.r); v_j[0] = nrm
            basis.X_C = np.outer(v_j, v_j) + 1.0e-6 * np.eye(self.r)
            basis.Y_C = np.outer(residual, v_j)
            basis.initialized = True
        else:
            v_j = self._weighted_lasso(residual, basis.Xi, weights)
            X_j = np.outer(v_j, v_j); Y_j = np.outer(residual, v_j)
            basis.X_C = (1 - self.eta_a) * basis.X_C + self.eta_a * X_j
            basis.Y_C = (1 - self.eta_a) * basis.Y_C + self.eta_a * Y_j

        basis.Xi = basis.Y_C @ np.linalg.pinv(basis.X_C)
        residual_recon = basis.Xi @ v_j
        basis.last_v = v_j
        basis.task_count += 1

        recon_err = float(np.linalg.norm(residual - residual_recon) /
                          max(np.linalg.norm(residual), 1.0e-8))
        if verbose:
            print(f"  task #{basis.task_count}  |v|={np.linalg.norm(v_j):.4f}  "
                  f"recon_err={recon_err:.4f}  final R={history['mean_reward'][-1]:+.4f}")

        return {"history": history, "v_j": v_j, "recon_err": recon_err,
                "varth_hat_norm": float(np.linalg.norm(theta_trained))}

    # ------------------------------------------------------------------
    # Deterministic evaluation roll-out
    # ------------------------------------------------------------------

    def evaluate(self, env, n_steps=500, deterministic=True):
        s = env.reset()
        out = {"reward": 0.0, "energy": 0.0, "harvest": 0.0,
               "q_history": [], "b_history": [], "e_per_slot": []}
        with torch.no_grad():
            for _ in range(n_steps):
                s_t = torch.as_tensor(s, dtype=torch.float32,
                                       device=self.device).unsqueeze(0)
                nodes = state_to_node_set_torch(s_t, env.N)
                z_per_node, z_global = self.feature(nodes)
                mu, log_std = self.head(z_per_node, z_global, env.N)
                u = mu if deterministic else Normal(mu, torch.exp(log_std)).sample()
                action = transform_action(u, env.P_0, env.N).squeeze(0).cpu().numpy()
                s, r, _, info = env.step(action)
                out["reward"] += r
                out["energy"] += info["energy_consumed"]
                out["harvest"] += info["energy_harvested"]
                out["q_history"].append(env.q.mean())
                out["b_history"].append(env.b.mean())
                out["e_per_slot"].append(info["energy_consumed"])
        return out
