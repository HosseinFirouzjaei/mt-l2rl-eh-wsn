"""
deepsets_nets.py
================

Permutation-invariant DeepSets architecture for the EH-WSN problem.

The state of any task is structured as a set of N+1 nodes (primary + N secondaries):
  primary node 0: features = [q_0, h_0, 1, 0]    (1 = is_primary, 0 = battery slot)
  secondary i:    features = [q_i, h_i, 0, b_i, h'_i]  (i > 0)

To handle the structural asymmetry (primary has no battery / no EH channel), we
pad every node's features to a common dimension and use binary indicator flags.

Per-node features (NODE_FEAT_DIM = 6):
  [q_i,        # queue length (bits)
   h_i,        # data channel gain
   b_i,        # battery (joules); 0 for primary
   h'_i,       # EH channel gain; 0 for primary
   is_primary, # 1 for primary, 0 for secondary
   is_secondary] # 1 for secondary, 0 for primary

The agents work on this set representation directly:
  z_i = phi(node_i)          # shared per-node MLP, output dim D
  z_agg = [mean_i z_i, max_i z_i]   # invariant pooling (concat: 2D)
  z_global = psi(z_agg)      # shared global MLP, output dim LATENT_DIM

The policy head then produces:
  p_0 = head_primary(z_global)                            # scalar
  alpha_n = head_alpha_per_node(z_global, z_n)            # one per node 0..N
  alpha'_n = head_eh_per_node(z_global, z_n)              # one per node 1..N

These per-node heads are shared across nodes within a task and across all
tasks -- the same permutation-invariant policy head is reused for every task in
the sequence, which is the structural basis for the multi-task transfer.

State -> set conversion is via `state_to_node_set(state, N)`.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


NODE_FEAT_DIM = 6
PER_NODE_LATENT = 32   # output dim of phi (per-node)
GLOBAL_LATENT = 64     # output dim of psi (global)


def state_to_node_set(state: np.ndarray, N: int) -> np.ndarray:
    """Convert a flat state vector (length 4N+2) into a (N+1, NODE_FEAT_DIM) node array.

    State layout: [q_0..q_N, b_1..b_N, h_0..h_N, h'_1..h'_N]
    """
    q = state[0 : N + 1]
    b = state[N + 1 : 2 * N + 1]                 # N entries, for nodes 1..N
    h = state[2 * N + 1 : 3 * N + 2]
    h_prime = state[3 * N + 2 : 4 * N + 2]       # N entries, for nodes 1..N

    nodes = np.zeros((N + 1, NODE_FEAT_DIM), dtype=np.float32)
    for i in range(N + 1):
        nodes[i, 0] = q[i]
        nodes[i, 1] = h[i]
        if i == 0:
            # primary: no battery, no EH channel
            nodes[i, 2] = 0.0
            nodes[i, 3] = 0.0
            nodes[i, 4] = 1.0  # is_primary
            nodes[i, 5] = 0.0  # is_secondary
        else:
            nodes[i, 2] = b[i - 1]
            nodes[i, 3] = h_prime[i - 1]
            nodes[i, 4] = 0.0
            nodes[i, 5] = 1.0
    return nodes


def state_to_node_set_torch(state: torch.Tensor, N: int) -> torch.Tensor:
    """Vectorized version for batched states (B, 4N+2) -> (B, N+1, NODE_FEAT_DIM)."""
    if state.dim() == 1:
        return torch.as_tensor(state_to_node_set(state.cpu().numpy(), N),
                                device=state.device)
    B = state.shape[0]
    q = state[:, 0 : N + 1]
    b = state[:, N + 1 : 2 * N + 1]
    h = state[:, 2 * N + 1 : 3 * N + 2]
    h_prime = state[:, 3 * N + 2 : 4 * N + 2]

    nodes = torch.zeros(B, N + 1, NODE_FEAT_DIM, device=state.device, dtype=state.dtype)
    nodes[:, :, 0] = q                           # all queues
    nodes[:, :, 1] = h                           # all channels
    # batteries: only for nodes 1..N
    nodes[:, 1:, 2] = b
    # EH channels: only for nodes 1..N
    nodes[:, 1:, 3] = h_prime
    # indicator flags
    nodes[:, 0, 4] = 1.0                         # is_primary for node 0
    nodes[:, 1:, 5] = 1.0                        # is_secondary for nodes 1..N
    return nodes


# =====================================================================
# Building blocks
# =====================================================================

class PerNodeEncoder(nn.Module):
    """phi: NODE_FEAT_DIM -> PER_NODE_LATENT, applied independently to each node."""

    def __init__(self, hidden=64, output_dim=PER_NODE_LATENT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, hidden), nn.Tanh(),
            nn.Linear(hidden, output_dim), nn.Tanh(),
        )
        self.output_dim = output_dim

    def forward(self, nodes):
        """nodes: (B, N+1, NODE_FEAT_DIM) -> (B, N+1, PER_NODE_LATENT)."""
        B, n_nodes, _ = nodes.shape
        flat = nodes.reshape(B * n_nodes, NODE_FEAT_DIM)
        out = self.net(flat)
        return out.reshape(B, n_nodes, self.output_dim)


class GlobalEncoder(nn.Module):
    """psi: aggregated set features -> GLOBAL_LATENT.

    Input is concat of [mean pool, max pool] of per-node features (2 * PER_NODE_LATENT).
    """

    def __init__(self, hidden=64, output_dim=GLOBAL_LATENT,
                 per_node_dim=PER_NODE_LATENT):
        super().__init__()
        in_dim = 2 * per_node_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, output_dim), nn.Tanh(),
        )
        self.output_dim = output_dim

    def forward(self, per_node_features):
        """per_node_features: (B, N+1, PER_NODE_LATENT) -> (B, GLOBAL_LATENT)."""
        z_mean = per_node_features.mean(dim=1)
        z_max = per_node_features.max(dim=1).values
        z_agg = torch.cat([z_mean, z_max], dim=-1)
        return self.net(z_agg)


class DeepSetsFeatureExtractor(nn.Module):
    """Full set-based feature extractor: phi + pool + psi.

    Returns BOTH the per-node features (for per-node action heads) AND the
    global representation (for the primary-power head).
    """

    def __init__(self, hidden=64,
                 per_node_dim=PER_NODE_LATENT, global_dim=GLOBAL_LATENT):
        super().__init__()
        self.phi = PerNodeEncoder(hidden=hidden, output_dim=per_node_dim)
        self.psi = GlobalEncoder(hidden=hidden, output_dim=global_dim,
                                  per_node_dim=per_node_dim)
        self.per_node_dim = per_node_dim
        self.global_dim = global_dim

    def forward(self, nodes):
        """nodes: (B, N+1, NODE_FEAT_DIM)
        Returns: (z_per_node: (B, N+1, PER_NODE_LATENT), z_global: (B, GLOBAL_LATENT))
        """
        z_per_node = self.phi(nodes)
        z_global = self.psi(z_per_node)
        return z_per_node, z_global


# =====================================================================
# Permutation-invariant policy head
# =====================================================================

class DeepSetsPolicyHead(nn.Module):
    """Permutation-invariant policy head, shared across all tasks.

    Produces, for an input set of N+1 nodes:
      - p_0:        scalar (raw, transformed downstream)
      - alpha_n:    one per node, n=0..N    (N+1 scalars)
      - alpha'_n:   one per node, n=1..N    (N scalars)

    Total raw outputs: 2N+2, matching the env action layout
      [p_0, alpha_0, ..., alpha_N, alpha'_1, ..., alpha'_N].

    The same MLP weights are used for all nodes (sharing across nodes) and
    across all tasks (the same head is reused for every task in the sequence).
    """

    def __init__(self, global_dim=GLOBAL_LATENT, per_node_dim=PER_NODE_LATENT,
                 hidden=64):
        super().__init__()
        # primary power head -- uses only global features
        self.head_p0 = nn.Sequential(
            nn.Linear(global_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # per-node alpha head -- uses (global, node) features
        self.head_alpha = nn.Sequential(
            nn.Linear(global_dim + per_node_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # per-node alpha' head -- uses (global, node) features. Only meaningful
        # for secondaries (we'll mask the primary's output downstream).
        self.head_alpha_prime = nn.Sequential(
            nn.Linear(global_dim + per_node_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # learnable log-std, broadcast to whatever action dim arises at runtime
        self.log_std_p0 = nn.Parameter(torch.zeros(1))
        self.log_std_alpha = nn.Parameter(torch.zeros(1))
        self.log_std_alpha_prime = nn.Parameter(torch.zeros(1))

    def forward(self, z_per_node, z_global, N: int):
        """z_per_node: (B, N+1, per_node_dim), z_global: (B, global_dim)
        Returns: mu (B, 2N+2), log_std (B, 2N+2)
        """
        B = z_global.shape[0]

        # p_0
        mu_p0 = self.head_p0(z_global)                                # (B, 1)

        # alpha_n for nodes 0..N
        z_global_expanded = z_global.unsqueeze(1).expand(B, N + 1, -1)
        z_alpha_in = torch.cat([z_global_expanded, z_per_node], dim=-1)
        mu_alpha = self.head_alpha(z_alpha_in).squeeze(-1)            # (B, N+1)

        # alpha'_n for nodes 1..N (drop node 0)
        z_eh_in = z_alpha_in[:, 1:, :]
        mu_alpha_prime = self.head_alpha_prime(z_eh_in).squeeze(-1)   # (B, N)

        mu = torch.cat([mu_p0, mu_alpha, mu_alpha_prime], dim=-1)     # (B, 2N+2)

        # broadcast log_stds: 1 for p_0, N+1 for alphas, N for alpha-primes
        log_std = torch.cat([
            self.log_std_p0.expand(B, 1),
            self.log_std_alpha.expand(B, N + 1),
            self.log_std_alpha_prime.expand(B, N),
        ], dim=-1)
        return mu, log_std


# =====================================================================
# Permutation-invariant critic
# =====================================================================

class DeepSetsCritic(nn.Module):
    """Critic V(s) using global pooled representation, shared across tasks."""

    def __init__(self, global_dim=GLOBAL_LATENT, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z_global):
        return self.net(z_global).squeeze(-1)


# =====================================================================
# Action transform (same as flat-MLP version)
# =====================================================================

def transform_action(u: torch.Tensor, P_0: float, N: int) -> torch.Tensor:
    """u: (B, 2N+2) raw -> env action (B, 2N+2).
    Layout: [p_0, alpha_0..alpha_N, alpha'_1..alpha'_N]
    """
    p_0 = 0.5 * P_0 * (torch.tanh(u[..., 0:1]) + 1.0)
    logits = torch.cat([u[..., 1:], torch.zeros_like(u[..., 0:1])], dim=-1)
    simplex = torch.softmax(logits, dim=-1)
    alphas = simplex[..., :-1]
    return torch.cat([p_0, alphas], dim=-1)
