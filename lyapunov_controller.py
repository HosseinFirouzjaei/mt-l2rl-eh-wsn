"""
lyapunov_controller.py
======================

Online per-slot Lyapunov drift-plus-penalty controller for the EH-WSN problem.

Implements the standard Neely-style drift-plus-penalty (NOT the bound presented
in Section III of the manuscript — see notes below).

Per-slot problem:
    min_{p_0, alpha, alpha'}  -2 sum_n q_n * d_n  +  V * sum_n p_n * alpha_n
    s.t.
        sum(alpha) + sum(alpha') <= 1
        0 <= alpha_n <= 1, 0 <= alpha'_n <= 1
        0 <= p_0 <= P_0
        secondary p_n via max-available rule: p_n = min(P_n, b_n / (alpha_n * dt))

This deviates from the manuscript's Eq. (opt-problem-Final2). The standard form
above is the correct max-weight scheduling drift bound (Neely, Stochastic Network
Optimization). Sumudu has signed off on this deviation; the manuscript's Section
III derivation must be revised before resubmission.

Alternating minimization (matching Algorithm 1's block structure):
    Block (b): {alpha_n}_{n=1..N}    -- secondary comm times       [numerical]
    Block (c): alpha_0                -- primary comm time          [closed-form]
    Block (d): p_0 and {alpha'_n}     -- primary TX power + EH times [closed-form + heuristic]

V is the energy-vs-stability tradeoff weight. Larger V -> less energy, longer
queues. Pass V as a hyperparameter; we'll sweep it in experiments.

Authors: H. M. Firouzjaei, R. Scaciota, S. Samarakoon (IEEE PIMRC 2025).
"""

import numpy as np
from scipy.optimize import minimize


class LyapunovController:
    def __init__(self, env, V=1.0e8, eps_a=1.0e-4, max_inner_iter=30):  # V calibrated for realistic uW-energy regime
        """
        Parameters
        ----------
        env : EHWSNEnv
            The environment instance (we read fixed physical params from it).
        V : float
            Drift-plus-penalty tradeoff parameter. Larger V => less energy.
            Default scale is set by the rough magnitude q*d ~ 1e13-1e14 in the
            paper's units, so V ~ 1e12 puts terms in comparable range. To be
            swept.
        eps_a : float
            Relative-decrease threshold for alternating-minimization termination.
        max_inner_iter : int
            Max number of alternating iterations per slot.
        """
        self.V = V
        self.eps_a = eps_a
        self.max_inner = max_inner_iter

        # Snapshot physical params from env
        self.N = env.N
        self.P_0 = env.P_0
        self.P_n = env.P_n
        self.B_max = env.B_max
        self.W = env.W_bw
        # noise_power = N_0 * W (in band)
        self.noise_power = env.noise_power
        self.dt = env.dt
        self.S_d = env.S_d
        self.A_d = env.A_d

    # =================================================================
    # Public API
    # =================================================================

    def act(self, state):
        """Compute the per-slot action via alternating minimization."""
        q, b, h, h_prime = self._parse_state(state)

        # Initialize feasible interior point
        n_slots = 2 * self.N + 1  # total time-fraction variables
        alpha = np.full(self.N + 1, 0.5 / n_slots)
        alpha_prime = np.full(self.N, 0.5 / n_slots)
        p_0 = 0.5 * self.P_0

        prev_obj = self._objective(p_0, alpha, alpha_prime, q, b, h)

        for it in range(self.max_inner):
            # Block (b): secondary alpha's
            alpha_new_sec = self._solve_secondary_alpha(
                p_0, alpha, alpha_prime, q, b, h
            )
            alpha[1:] = alpha_new_sec

            # Block (c): primary alpha_0 (closed form, linear)
            alpha[0] = self._solve_primary_alpha(
                p_0, alpha, alpha_prime, q, h
            )

            # Block (d): primary p_0 (closed-form water-filling)
            #            and alpha' (heuristic, see note in module docstring)
            p_0 = self._solve_primary_power(alpha, q, h)
            alpha_prime = self._allocate_eh_time(alpha, b)

            new_obj = self._objective(p_0, alpha, alpha_prime, q, b, h)
            rel_decrease = abs(new_obj - prev_obj) / max(abs(prev_obj), 1.0e-12)
            if rel_decrease < self.eps_a:
                break
            prev_obj = new_obj

        action = np.concatenate([[p_0], alpha, alpha_prime])
        # Final feasibility projection (defensive)
        action = self._project(action)
        return action

    # =================================================================
    # Internals
    # =================================================================

    def _parse_state(self, state):
        N = self.N
        q = state[0:N + 1]
        b = state[N + 1:2 * N + 1]
        h = state[2 * N + 1:3 * N + 2]
        h_prime = state[3 * N + 2:4 * N + 2]
        return q, b, h, h_prime

    def _secondary_p_n(self, alpha_n, b_n):
        """Max-available-power rule for one secondary."""
        if alpha_n <= 1e-12:
            return 0.0
        return min(self.P_n, b_n / (alpha_n * self.dt))

    def _d_n(self, p_n, h_n, alpha_n):
        """Transmitted data (bits per slot) for node n."""
        if alpha_n <= 1e-12 or p_n <= 1e-15:
            return 0.0
        sinr = p_n * h_n / self.noise_power
        rate = self.W * np.log2(1.0 + sinr)  # bits/s
        return rate * alpha_n * self.dt

    def _objective(self, p_0, alpha, alpha_prime, q, b, h):
        """Per-slot objective:  -2 sum_n q_n d_n  +  V sum_n p_n alpha_n."""
        # Primary
        d_0 = self._d_n(p_0, h[0], alpha[0])
        throughput_term = q[0] * d_0
        energy_term = p_0 * alpha[0]
        # Secondaries
        for n in range(self.N):
            p_n = self._secondary_p_n(alpha[n + 1], b[n])
            d_n = self._d_n(p_n, h[n + 1], alpha[n + 1])
            throughput_term += q[n + 1] * d_n
            energy_term += p_n * alpha[n + 1]
        return -2.0 * throughput_term + self.V * energy_term

    # ----------------------------------------------------------------
    # Block (b): secondary alpha's
    # ----------------------------------------------------------------

    def _solve_secondary_alpha(self, p_0, alpha, alpha_prime, q, b, h):
        """Optimize {alpha_n}_{n=1..N} numerically.

        Variables: x in R^N, x[n-1] = alpha_n for n=1..N.
        Budget remaining: T_b = 1 - alpha_0 - sum(alpha').
        """
        T_b = max(0.0, 1.0 - alpha[0] - alpha_prime.sum())
        if T_b <= 1e-9:
            return np.zeros(self.N)

        q_sec = q[1:]
        h_sec = h[1:]

        def obj(x):
            tot = 0.0
            for n in range(self.N):
                p_n = self._secondary_p_n(x[n], b[n])
                d_n = self._d_n(p_n, h_sec[n], x[n])
                tot += -2.0 * q_sec[n] * d_n + self.V * p_n * x[n]
            return tot

        # Initial point: equal split within budget
        x0 = np.full(self.N, T_b / max(self.N, 1) * 0.5)
        bounds = [(0.0, min(1.0, T_b)) for _ in range(self.N)]
        constraints = [{
            "type": "ineq",
            "fun": lambda x: T_b - x.sum(),  # sum(x) <= T_b
        }]

        try:
            res = minimize(
                obj, x0, method="SLSQP", bounds=bounds,
                constraints=constraints,
                options={"maxiter": 50, "ftol": 1e-6, "disp": False},
            )
            x_opt = np.clip(res.x, 0.0, 1.0)
            # Defensive: enforce budget
            s = x_opt.sum()
            if s > T_b:
                x_opt = x_opt * (T_b / s)
            return x_opt
        except Exception:
            # Fallback: zero allocation
            return np.zeros(self.N)

    # ----------------------------------------------------------------
    # Block (c): primary alpha_0
    # ----------------------------------------------------------------

    def _solve_primary_alpha(self, p_0, alpha, alpha_prime, q, h):
        """Linear in alpha_0; corner solution.

        Objective contribution:
            alpha_0 * [V*p_0 - 2*q_0*W*log2(1 + p_0*h_0/noise_power)]
        """
        T_c = max(0.0, 1.0 - alpha[1:].sum() - alpha_prime.sum())
        if T_c <= 1e-9 or p_0 <= 1e-15:
            return 0.0
        sinr = p_0 * h[0] / self.noise_power
        rate = self.W * np.log2(1.0 + sinr)  # bits/s
        coef = self.V * p_0 - 2.0 * q[0] * rate * self.dt
        return T_c if coef < 0.0 else 0.0

    # ----------------------------------------------------------------
    # Block (d): primary power p_0 (water-filling-like closed form)
    # ----------------------------------------------------------------

    def _solve_primary_power(self, alpha, q, h):
        """Water-filling for p_0 with alpha_0 fixed.

        d/dp_0 of objective = alpha_0 * [V - 2*q_0*W*(h_0/noise_power)
                                          / (ln(2) * (1 + p_0*h_0/noise_power))] * dt
        Setting to zero:
            1 + p_0 h_0/noise = 2*q_0*W*(h_0/noise)*dt / (ln(2) * V)
            p_0 = [2*q_0*W*dt / (ln(2) * V)] - noise/h_0
        Clamp to [0, P_0].
        """
        if alpha[0] <= 1e-12 or h[0] <= 1e-15:
            return 0.0  # primary not transmitting; pick low p_0 (helps harvest)
        if q[0] <= 0.0:
            return 0.0
        wf = (2.0 * q[0] * self.W * self.dt) / (np.log(2.0) * self.V) - self.noise_power / h[0]
        return float(np.clip(wf, 0.0, self.P_0))

    # ----------------------------------------------------------------
    # EH time allocation: heuristic (alpha' not in Lyapunov objective)
    # ----------------------------------------------------------------

    def _allocate_eh_time(self, alpha, b):
        """Allocate residual time among secondaries proportional to battery deficit.

        DESIGN NOTE: alpha' does not appear in the data-queue Lyapunov per-slot
        objective. Without an extra design choice, the controller would set
        alpha' = 0, batteries would drain, and the controller would become
        infeasible after a few slots. We use a simple proportional allocation:
        secondaries with lower battery get more harvesting time.

        A more principled approach is to add an energy virtual queue (Neely
        Sec. 4.x); flagged for follow-up.
        """
        T_eh = max(0.0, 1.0 - alpha.sum())
        if T_eh <= 1e-9:
            return np.zeros(self.N)
        deficit = np.maximum(self.B_max - b, 0.0)
        if deficit.sum() <= 1e-15:
            # All batteries full; distribute equally as a soft heuristic
            return np.full(self.N, T_eh / self.N)
        return T_eh * deficit / deficit.sum()

    # ----------------------------------------------------------------
    # Defensive projection
    # ----------------------------------------------------------------

    def _project(self, action):
        p_0 = float(np.clip(action[0], 0.0, self.P_0))
        alpha = np.clip(action[1:1 + self.N + 1], 0.0, 1.0)
        alpha_prime = np.clip(action[1 + self.N + 1:], 0.0, 1.0)
        s = alpha.sum() + alpha_prime.sum()
        if s > 1.0:
            alpha /= s
            alpha_prime /= s
        return np.concatenate([[p_0], alpha, alpha_prime])
