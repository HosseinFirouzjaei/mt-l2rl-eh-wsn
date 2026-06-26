"""
eh_wsn_env.py
=============

Energy-Harvesting Wireless Sensor Network environment for the MT-L2RL paper.

Companion code for:
    H. M. Firouzjaei, R. Scaciota and S. Samarakoon, "Multi-Task Lifelong
    Reinforcement Learning for Wireless Sensor Networks," 2025 IEEE 36th
    International Symposium on Personal, Indoor and Mobile Radio Communications
    (PIMRC), Istanbul, Turkiye, 2025, pp. 1-6.
    doi: 10.1109/PIMRC62392.2025.11274611

A single network domain (fixed number of nodes N) is exposed to a sequence of
tasks that differ in their traffic / channel / harvesting statistics
(lambda_a, zeta, zeta_prime, lambda_eff). The agent must adapt to each new task
while transferring knowledge from the tasks it has already solved.

State vector (dim S_d = 4N + 2):
    [q_0, q_1, ..., q_N, b_1, ..., b_N, h_0, ..., h_N, h'_1, ..., h'_N]
    - q_n: queue length of TX_n in bits (n = 0..N)
    - b_n: battery level of TX_n in joules (n = 1..N)
    - h_n: instantaneous norm of data-channel gain (n = 0..N)
    - h'_n: instantaneous norm of EH-channel gain (n = 1..N)

Action vector (dim A_d = 2N + 2):
    [p_0, alpha_0, alpha_1, ..., alpha_N, alpha'_1, ..., alpha'_N]
    - p_0: primary TX power in W (in [0, P_0])
    - alpha_n: fraction of slot used for (TX_n, RX_n) data transmission (n = 0..N)
    - alpha'_n: fraction of slot used for EH at TX_n (n = 1..N)
    - constraint: sum(alpha) + sum(alpha') <= 1 (idle time = 1 - sum)

Secondary TX powers p_n (n >= 1) are determined by max-available rule:
    p_n = min(P_n, b_n / (alpha_n * dt))  if alpha_n > 0, else 0

Documented assumptions (please review):
    A1. Slot duration dt = 1.0 s (implied by formula dimensional consistency).
    A2. Secondary max power P_n = 100 mW (not in Table III; chosen so P_n * dt = B_max).
    A3. Reward terms normalized (Option B): battery overflow scaled by B_max,
        residual queue scaled by buffer capacity rho. With this normalization,
        nu_b = nu_q = 1.0 makes the three reward components comparable in scale.
    A4. Initial conditions: q = 0, b = B_max / 2.
    A5. Battery overflow penalty applied to b_{t+1} (post-update, pre-clip).
    A6. Out-of-bound actions are projected onto the feasible set rather than rejected.

Authors: H. M. Firouzjaei, R. Scaciota, S. Samarakoon (IEEE PIMRC 2025).
"""

import numpy as np


class EHWSNEnv:
    def __init__(
        self,
        # Network size
        N: int,
        # Task-specific (non-stationary across periods) parameters
        lambda_a: float,        # PPP arrival rate, kbit/s
        zeta: float,            # Rayleigh scale for data channels h_n
        zeta_prime: float,      # Rayleigh scale for EH channels h'_n
        lambda_eff: float,      # power conversion efficiency, in (0, 1]
        # ---- Fixed physical parameters ----
        # Two parameter sets are provided. The REALISTIC set (default) is
        # grounded in narrowband EH-WSN literature; the original (paper Table
        # III) values are preserved in comments for reference. See the channel
        # calibration note below for the path-loss derivation.
        #
        # Sources:
        #   [LoRa/NB-IoT] LoRaWAN BW 125/250 kHz, NB-IoT 180 kHz; data rates
        #       0.3-50 kbps (LoRa) / up to 250 kbps (NB-IoT/Zigbee).
        #   [Qiu2018] Qiu et al., "Lyapunov optimization for EH wireless sensor
        #       communications," IEEE IoT J. 2018: harvesting efficiency 20%,
        #       Rayleigh fading, operating SNR sweep -10..54 dB with the
        #       energy-management-relevant regime at the low end (~-10..15 dB).
        #   [EHcomm] Ozel et al. / analogous EH-comm setups: ~110 dB path loss
        #       at ~1 km giving Mbps-scale rates at mW powers.
        P_0: float = 0.500,             # primary max TX power, W (0.5 W @900MHz, hardware-typical) [was 0.300]
        P_n: float = 0.025,             # secondary max TX power, W (25 mW = 14 dBm, LoRa end-device) [was 0.100]
        B_max: float = 1.0e-3,          # battery capacity, J (1 mJ supercap, matched to uW RF harvesting) [was 0.100]
        W_bw: float = 2.0e5,            # bandwidth, Hz (200 kHz narrowband WSN) [was 5.0e6]
        N0_dBm_per_Hz: float = -170.0,  # AWGN PSD (thermal -174 + ~4 dB NF) [was -120.0]
        target_sinr_dB: float = 5.0,    # operating mean SINR at P_n; sets comm path loss. In Qiu2018's realistic regime. SWEEPABLE.
        path_loss_dB: float = None,     # if set, overrides target_sinr_dB calibration (comm channel)
        node_distance_m: float = 1.0,   # primary<->secondary distance for RF-WPT harvesting path loss (Friis, 900 MHz)
        carrier_freq_Hz: float = 9.0e8, # 900 MHz ISM band (for Friis WPT path loss)
        rho_capacity: float = 1.0e6,    # data buffer capacity, bits (1 Mbit realistic sensor buffer) [was 1.0e9]
        A_max: float = 1.0e5,           # max arrival per slot, bits (= 100 kbit)
        slot_duration: float = 0.1,     # dt in seconds (100 ms frame, realistic WSN) [was 1.0]
        # Reward penalty coefficients (A3)
        nu_b: float = 1.0,
        nu_q: float = 1.0,
        # Initial conditions (A4)
        q_init: float = 0.0,
        b_init_frac: float = 0.5,
        # RNG
        seed: int = None,
    ):
        self.N = int(N)
        self.S_d = 4 * self.N + 2
        self.A_d = 2 * self.N + 2

        # Task-specific
        # lambda_a is given in kbit/s; convert to bit/s for arithmetic
        self.lambda_a_bps = lambda_a * 1.0e3
        self.zeta = zeta
        self.zeta_prime = zeta_prime
        self.lambda_eff = lambda_eff

        # Fixed
        self.P_0 = P_0
        self.P_n = P_n
        self.B_max = B_max
        self.W_bw = W_bw
        # Convert N0 from dBm/Hz to W/Hz: -120 dBm/Hz = 1e-15 W/Hz
        self.N_0 = 10.0 ** (N0_dBm_per_Hz / 10.0) * 1.0e-3  # W/Hz
        self.noise_power = self.N_0 * self.W_bw             # noise in band, W

        # ---- Channel calibration: large-scale path loss x small-scale Rayleigh ----
        # The paper's channel is Rayleigh fading h ~ Rayleigh(zeta) with rate
        #   d = W log2(1 + p*h_eff/N0) * alpha.
        # The original parameters omit large-scale path loss, giving SINR ~67 dB
        # (physically impossible for WSN). We restore realism by modeling the
        # effective channel gain as h_eff = G * h, where G is a fixed large-scale
        # path-loss gain and h ~ Rayleigh(zeta) is small-scale fading (unchanged,
        # task-varying). G is calibrated so the MEAN SINR at reference power P_n
        # equals target_sinr_dB, placing operation in Qiu2018's realistic regime.
        #   mean SINR = P_n * G * E[h] / noise_power,  E[h] = zeta_ref*sqrt(pi/2)
        # => G = sinr_lin * noise_power / (P_n * E[h]).
        if path_loss_dB is not None:
            self.path_loss = 10.0 ** (path_loss_dB / 10.0)
        else:
            zeta_ref = 0.3   # reference Rayleigh scale (mid of task range) for calibration
            Eh = zeta_ref * np.sqrt(np.pi / 2.0)
            sinr_lin = 10.0 ** (target_sinr_dB / 10.0)
            self.path_loss = sinr_lin * self.noise_power / (P_n * Eh)
        self.path_loss_dB_effective = 10.0 * np.log10(self.path_loss)
        self.target_sinr_dB = target_sinr_dB

        # ---- RF-WPT harvesting-channel path loss (Friis free-space) ----
        # The harvesting channel (primary -> secondary) is also a wireless link
        # subject to large-scale path loss. The original model omitted this,
        # making harvested power unrealistically large (mW-scale). We apply
        # Friis free-space path loss at the node distance so harvested power is
        # the uW-scale that real RF energy transfer delivers:
        #   G_wpt = (c / (4*pi*d*f))^2   (unit antenna gains)
        # Combined with the Rayleigh EH fading h', the harvested power becomes
        #   p_harvest = lambda_eff * (P_0 - p_0)/N * G_wpt * h'.
        # Source: Friis transmission equation; hardware anchor (0.5 W @900 MHz
        # -> uW-scale received at meter distances; self-powered at ~13 m).
        c_light = 3.0e8
        wavelength = c_light / carrier_freq_Hz
        self.node_distance_m = node_distance_m
        self.wpt_path_loss = (wavelength / (4.0 * np.pi * node_distance_m)) ** 2
        self.wpt_path_loss_dB = 10.0 * np.log10(self.wpt_path_loss)
        self.rho_capacity = rho_capacity
        self.A_max = A_max
        self.dt = slot_duration

        # Reward penalties
        self.nu_b = nu_b
        self.nu_q = nu_q

        # Initial conditions
        self.q_init = q_init
        self.b_init = b_init_frac * B_max

        # RNG
        self.rng = np.random.default_rng(seed)

        # State
        self.q = None
        self.b = None
        self.h = None
        self.h_prime = None
        self.t = 0

        self.reset()

    # --------------------------------------------------------------
    # Core API
    # --------------------------------------------------------------

    def reset(self):
        self.q = np.full(self.N + 1, self.q_init, dtype=np.float64)
        self.b = np.full(self.N, self.b_init, dtype=np.float64)
        self.h = self.rng.rayleigh(scale=self.zeta, size=self.N + 1)
        self.h_prime = self.rng.rayleigh(scale=self.zeta_prime, size=self.N)
        self.t = 0
        return self._state()

    def step(self, action: np.ndarray):
        """
        Take one slot-level step.

        Parameters
        ----------
        action : np.ndarray shape (A_d,)
            Raw action; will be projected onto the feasible set (A6).

        Returns
        -------
        obs : np.ndarray shape (S_d,)
        reward : float
        done : bool   (always False; episode length is controlled externally)
        info : dict
        """
        p_0, alpha, alpha_prime = self._parse_action(action)
        p_0, alpha, alpha_prime = self._project_action(p_0, alpha, alpha_prime)

        # Secondary powers via max-available rule
        p_sec = np.zeros(self.N)
        for n in range(self.N):
            if alpha[n + 1] > 1e-12:
                cap_from_battery = self.b[n] / (alpha[n + 1] * self.dt)
                p_sec[n] = min(self.P_n, cap_from_battery)
        # Full power vector [p_0, p_1, ..., p_N]
        p_full = np.concatenate([[p_0], p_sec])

        # Transmitted data per node (bits per slot)
        # Effective channel gain = large-scale path loss (G) x small-scale Rayleigh (h).
        sinr = p_full * (self.path_loss * self.h) / self.noise_power
        rate_bps = self.W_bw * np.log2(1.0 + sinr)       # bits/s
        d = rate_bps * alpha * self.dt                   # bits per slot

        # Arrivals: Poisson(lambda * dt), capped at A_max
        arrivals_mean = self.lambda_a_bps * self.dt
        arrivals = self.rng.poisson(lam=arrivals_mean, size=self.N + 1).astype(np.float64)
        arrivals = np.minimum(arrivals, self.A_max)

        # Energy used for TX (J)
        e_tx_primary = p_0 * alpha[0] * self.dt
        e_tx_secondary = p_sec * alpha[1:] * self.dt
        e_tx_total = e_tx_primary + e_tx_secondary.sum()

        # Harvested power and energy at each secondary
        # p'_n = lambda_eff * (P_0 - p_0) / N * G_wpt * h'_n   (with RF-WPT path loss)
        p_harvest = self.lambda_eff * (self.P_0 - p_0) / self.N * self.wpt_path_loss * self.h_prime
        e_harvest = p_harvest * alpha_prime * self.dt    # J per secondary

        # Pre-update residuals for reward
        residual_queue = np.maximum(self.q - d, 0.0)

        # State updates
        q_new = residual_queue + arrivals
        q_new = np.minimum(q_new, self.rho_capacity)

        b_new_unclipped = self.b - e_tx_secondary + e_harvest
        battery_overflow = np.maximum(b_new_unclipped - self.B_max, 0.0)
        b_new = np.clip(b_new_unclipped, 0.0, self.B_max)

        # Reward (Option B: terms normalized so nu_b = nu_q = 1 is meaningful)
        #   energy term:           J (order 0.01-0.3 per slot)
        #   battery overflow term: fraction of B_max (order 0-1 per node)
        #   residual queue term:   fraction of buffer capacity (order 0-1 per node)
        battery_overflow_frac = battery_overflow / self.B_max
        residual_queue_frac = residual_queue / self.rho_capacity
        reward = (
            -e_tx_total
            - self.nu_b * battery_overflow_frac.sum()
            - self.nu_q * residual_queue_frac.sum()
        )

        # Commit state
        self.q = q_new
        self.b = b_new
        self.h = self.rng.rayleigh(scale=self.zeta, size=self.N + 1)
        self.h_prime = self.rng.rayleigh(scale=self.zeta_prime, size=self.N)
        self.t += 1

        info = {
            "energy_consumed": float(e_tx_total),
            "energy_harvested": float(e_harvest.sum()),
            "data_transmitted": float(d.sum()),
            "arrivals": float(arrivals.sum()),
            "avg_queue": float(self.q.mean()),
            "avg_battery": float(self.b.mean()),
            "battery_overflow": float(battery_overflow.sum()),
            "residual_queue": float(residual_queue.sum()),
            "p_full": p_full,
            "alpha": alpha,
            "alpha_prime": alpha_prime,
        }
        return self._state(), float(reward), False, info

    # --------------------------------------------------------------
    # Helpers
    # --------------------------------------------------------------

    def _state(self) -> np.ndarray:
        return np.concatenate([self.q, self.b, self.h, self.h_prime])

    def _parse_action(self, action):
        p_0 = float(action[0])
        alpha = np.asarray(action[1:1 + (self.N + 1)], dtype=np.float64).copy()
        alpha_prime = np.asarray(
            action[1 + (self.N + 1):1 + (self.N + 1) + self.N],
            dtype=np.float64,
        ).copy()
        return p_0, alpha, alpha_prime

    def _project_action(self, p_0, alpha, alpha_prime):
        # Box constraints
        p_0 = float(np.clip(p_0, 0.0, self.P_0))
        alpha = np.clip(alpha, 0.0, 1.0)
        alpha_prime = np.clip(alpha_prime, 0.0, 1.0)
        # Time budget: scale down if sum exceeds 1
        total = alpha.sum() + alpha_prime.sum()
        if total > 1.0:
            alpha /= total
            alpha_prime /= total
        return p_0, alpha, alpha_prime

    # --------------------------------------------------------------
    # Convenience: random and heuristic policies for sanity checks
    # --------------------------------------------------------------

    def sample_random_action(self):
        """Uniformly random action, then projected onto feasible set."""
        p_0 = self.rng.uniform(0.0, self.P_0)
        # Sample time fractions from Dirichlet (so they're feasible)
        # 2N+1 time fractions + idle slack -> 2N+2 categories
        weights = self.rng.dirichlet(alpha=np.ones(2 * self.N + 2))
        # First 2N+1 weights are time fractions; last is idle
        alpha = weights[:self.N + 1]
        alpha_prime = weights[self.N + 1:2 * self.N + 1]
        action = np.concatenate([[p_0], alpha, alpha_prime])
        return action

    def zero_action(self):
        return np.zeros(self.A_d)
