"""
experiment_runner.py
====================

Multi-task lifelong RL experiment on a SINGLE network domain (N=2) with four
sequential tasks. Three methods are compared:

  * MT-L2RL  -- our method: a single persistent agent that solves the four tasks
                in sequence, warm-starting each new task from the shared low-rank
                basis accumulated over the tasks already solved.
  * PG-RL    -- matched PPO baseline, reinitialized from scratch on every task
                (no cross-task transfer).
  * Lyapunov -- model-based drift-plus-penalty controller (no learning); used as
                a fixed reference reward level.

The runner records, for every seed and every task, the per-iteration training
reward of MT-L2RL and PG-RL (this is what Figure 1 plots), plus the mean reward
of the Lyapunov controller per task (a horizontal reference line in Figure 1).

Usage:
    python experiment_runner.py \\
        --n-seeds 5 --n-iter-mt 25 --n-iter-pg 40 \\
        --steps-per-iter 256 --t-eval 500 --output-dir results
"""

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

from eh_wsn_env import EHWSNEnv
from lyapunov_controller import LyapunovController
from pg_rl_ds import DSPPOAgent as PPOAgent
from mt_l2rl import MTL2RLAgent


# Single domain (N=2), four tasks. Realistic low-rate RF-powered sensor traffic
# (tens of bit/s payloads) feasible under uW RF-WPT harvesting.
#   lambda_a in kbit/s; lambda_eff = RF-to-DC efficiency (<= ~0.5 realistic).
TASKS = [
    dict(N=2, lambda_a=0.010, zeta=0.2, zeta_prime=0.1, lambda_eff=0.2),  # T1
    dict(N=2, lambda_a=0.020, zeta=0.3, zeta_prime=0.2, lambda_eff=0.3),  # T2
    dict(N=2, lambda_a=0.030, zeta=0.1, zeta_prime=0.3, lambda_eff=0.4),  # T3
    dict(N=2, lambda_a=0.040, zeta=0.5, zeta_prime=0.4, lambda_eff=0.5),  # T4
]


def iters_to_conv(rewards, threshold=0.95):
    arr = np.asarray(rewards)
    if len(arr) == 0:
        return 0
    target = arr.min() + threshold * (arr.max() - arr.min())
    for i, r in enumerate(arr):
        if r >= target:
            return i + 1
    return len(arr)


def eval_mean_reward(task, policy_fn, eval_seeds=(100, 200, 300), T=500):
    """Mean per-step reward of a fixed (non-learning) policy on one task,
    averaged over several evaluation seeds. Comparable to the per-iteration
    `mean_reward` recorded during training."""
    means = []
    for s in eval_seeds:
        env = EHWSNEnv(**task, seed=s)
        state = env.reset()
        tot = 0.0
        for _ in range(T):
            state, r, _, _ = env.step(policy_fn(state, env))
            tot += r
        means.append(tot / T)
    return float(np.mean(means)), float(np.std(means))


def make_lyap_policy(V):
    def policy_fn(state, env):
        return LyapunovController(env, V=V).act(state)
    return policy_fn


def run_mt_l2rl_seed(seed, n_local_iter, steps_per_iter):
    """One MT-L2RL agent solving the four tasks in sequence (lifelong)."""
    agent = MTL2RLAgent(seed=seed, device="cpu")
    results = []
    for i, task in enumerate(TASKS):
        env = EHWSNEnv(**task, seed=seed * 1000 + i)
        train = agent.process_task(env, n_local_iter=n_local_iter,
                                   steps_per_iter=steps_per_iter, verbose=False)
        results.append(dict(
            task_idx=i, history=train["history"],
            iters_to_conv=iters_to_conv(train["history"]["mean_reward"]),
            final_R=train["history"]["mean_reward"][-1],
            recon_err=train["recon_err"],
        ))
    return results


def run_pg_rl_seed(seed, n_iter, steps_per_iter):
    """PG-RL: a fresh PPO agent per task (no transfer)."""
    results = []
    for i, task in enumerate(TASKS):
        env = EHWSNEnv(**task, seed=seed * 1000 + i)
        agent = PPOAgent(env, seed=seed * 1000 + i, device="cpu")
        hist = agent.train(n_iterations=n_iter, steps_per_iter=steps_per_iter, verbose=False)
        results.append(dict(
            task_idx=i, history=hist,
            iters_to_conv=iters_to_conv(hist["mean_reward"]),
            final_R=hist["mean_reward"][-1],
        ))
    return results


def run_lyapunov(V, T_eval):
    """Lyapunov reference reward per task (computed once; no learning involved)."""
    out = []
    policy_fn = make_lyap_policy(V)
    for task in TASKS:
        m, sd = eval_mean_reward(task, policy_fn, T=T_eval)
        out.append(dict(reward_mean=m, reward_std=sd))
    return out


def main(n_seeds=5, n_iter_mt=25, n_iter_pg=40, steps_per_iter=256,
         T_eval=500, V_lyapunov=1.0e8, output_dir="results"):

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_results = {
        "tasks": TASKS,
        "config": dict(n_seeds=n_seeds, n_iter_mt=n_iter_mt, n_iter_pg=n_iter_pg,
                       steps_per_iter=steps_per_iter, T_eval=T_eval,
                       V_lyapunov=V_lyapunov),
        "mtl2rl": [], "pg_rl": [], "lyapunov": [],
    }

    for seed in range(n_seeds):
        print(f"\n=========== seed {seed} ===========")

        print("  MT-L2RL...", end="", flush=True); t0 = time.time()
        all_results["mtl2rl"].append(run_mt_l2rl_seed(seed, n_iter_mt, steps_per_iter))
        print(f" {time.time() - t0:.1f}s")

        print("  PG-RL...", end="", flush=True); t0 = time.time()
        all_results["pg_rl"].append(run_pg_rl_seed(seed, n_iter_pg, steps_per_iter))
        print(f" {time.time() - t0:.1f}s")

        with open(out / "results.pkl", "wb") as f:
            pickle.dump(all_results, f)
        print(f"  -> saved (seed {seed + 1}/{n_seeds})")

    print("\n  Lyapunov reference...", end="", flush=True); t0 = time.time()
    all_results["lyapunov"] = run_lyapunov(V_lyapunov, T_eval)
    print(f" {time.time() - t0:.1f}s")
    with open(out / "results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    print(f"\nDone. Final results: {out / 'results.pkl'}")
    return all_results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--n-iter-mt", type=int, default=25)
    p.add_argument("--n-iter-pg", type=int, default=40)
    p.add_argument("--steps-per-iter", type=int, default=256)
    p.add_argument("--t-eval", type=int, default=500)
    p.add_argument("--v-lyap", type=float, default=1.0e8)  # calibrated for realistic energy scale
    p.add_argument("--output-dir", type=str, default="results")
    args = p.parse_args()
    main(n_seeds=args.n_seeds, n_iter_mt=args.n_iter_mt, n_iter_pg=args.n_iter_pg,
         steps_per_iter=args.steps_per_iter, T_eval=args.t_eval,
         V_lyapunov=args.v_lyap, output_dir=args.output_dir)
