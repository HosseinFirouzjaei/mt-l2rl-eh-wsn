"""
plot_figure1.py
===============

Figure 1 -- per-task training trajectories on the single domain (four tasks).

The figure tells the multi-task story directly: from the second task onward,
MT-L2RL starts at a HIGHER reward than PG-RL (because it warm-starts from the
shared low-rank basis accumulated over the tasks already solved) and reaches its
plateau in FEWER iterations (faster convergence). PG-RL relearns each task from
scratch. The Lyapunov controller does not learn, so it is drawn as a horizontal
reference line at its mean reward.

Curves are the mean over seeds with a +/- std band. MT-L2RL trains for fewer
iterations than PG-RL; past its training end its final value is held (dotted,
lighter) out to PG-RL's length so the iteration axis is shared and the
convergence comparison is fair.

Outputs PDF + SVG into --output-dir.

Usage:
    MPLBACKEND=Agg python plot_figure1.py \\
        --results results/results.pkl --output-dir figures
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 25,
    "axes.linewidth": 1.4,
    "lines.linewidth": 2.8,
    "lines.markersize": 11,
    "legend.fontsize": 18,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "0.4",
    "axes.labelsize": 25,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

COLOR = {"MT-L2RL": "blue", "PG-RL": "green", "Lyapunov": "red"}
LINESTYLE = {"MT-L2RL": "-", "PG-RL": "--", "Lyapunov": "-."}


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _curves(results, key, t):
    """(n_seeds, m) array of per-seed reward curves for task t, truncated to the
    shortest seed so every seed contributes at every plotted iteration."""
    ns = len(results[key])
    cs = [results[key][s][t]["history"]["mean_reward"] for s in range(ns)]
    m = min(len(c) for c in cs)
    return np.array([c[:m] for c in cs], dtype=np.float64)


def figure1(results, output_path):
    tasks = results["tasks"]
    n_tasks = len(tasks)
    has_lyap = "lyapunov" in results and len(results.get("lyapunov", [])) == n_tasks

    fig, axes = plt.subplots(1, n_tasks, figsize=(6.0 * n_tasks, 5.2), sharex=False)
    if n_tasks == 1:
        axes = [axes]

    for i in range(n_tasks):
        ax = axes[i]
        a_mt = _curves(results, "mtl2rl", i)
        a_pg = _curves(results, "pg_rl", i)
        m_mt, m_pg = a_mt.shape[1], a_pg.shape[1]

        # MT-L2RL active training (solid)
        ax.plot(range(m_mt), a_mt.mean(0), color=COLOR["MT-L2RL"],
                linestyle=LINESTYLE["MT-L2RL"], label="MT-L2RL", linewidth=2.8)
        ax.fill_between(range(m_mt), a_mt.mean(0) - a_mt.std(0),
                        a_mt.mean(0) + a_mt.std(0), color=COLOR["MT-L2RL"], alpha=0.18)
        # MT-L2RL post-training hold (dotted, lighter) out to PG-RL length
        if m_pg > m_mt:
            fm, fs = a_mt.mean(0)[-1], a_mt.std(0)[-1]
            xh = np.arange(m_mt - 1, m_pg)
            ax.plot(xh, np.full(len(xh), fm), color=COLOR["MT-L2RL"],
                    linestyle=":", linewidth=2.0, alpha=0.65)
            ax.fill_between(xh, fm - fs, fm + fs, color=COLOR["MT-L2RL"], alpha=0.10)

        # PG-RL
        ax.plot(range(m_pg), a_pg.mean(0), color=COLOR["PG-RL"],
                linestyle=LINESTYLE["PG-RL"], label="PG-RL", linewidth=2.8)
        ax.fill_between(range(m_pg), a_pg.mean(0) - a_pg.std(0),
                        a_pg.mean(0) + a_pg.std(0), color=COLOR["PG-RL"], alpha=0.18)

        # Lyapunov horizontal reference line
        if has_lyap:
            ly = results["lyapunov"][i]
            xmax = max(m_mt, m_pg) - 1
            ax.hlines(ly["reward_mean"], 0, xmax, color=COLOR["Lyapunov"],
                      linestyle=LINESTYLE["Lyapunov"], linewidth=2.4, label="Lyapunov")
            ax.fill_between([0, xmax],
                            ly["reward_mean"] - ly["reward_std"],
                            ly["reward_mean"] + ly["reward_std"],
                            color=COLOR["Lyapunov"], alpha=0.10)

        ax.set_title(f"Task {i + 1}", fontsize=22)
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        ax.set_xlabel("Iteration", fontsize=22)
        if i == 0:
            ax.set_ylabel("Mean reward", fontsize=22)
            ax.legend(loc="lower right", fontsize=16)

    plt.tight_layout()
    pdf = output_path.with_suffix(".pdf")
    fig.savefig(pdf)
    fig.savefig(pdf.with_suffix(".svg"))
    plt.close(fig)
    print(f"  saved {pdf}")
    print(f"  saved {pdf.with_suffix('.svg')}")


def main(results_path, output_dir="figures"):
    results = load(results_path)
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {results_path}: n_seeds={len(results['mtl2rl'])}, "
          f"n_tasks={len(results['tasks'])}")
    figure1(results, out / "Figure1.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=str, default="results/results.pkl")
    p.add_argument("--output-dir", type=str, default="figures")
    args = p.parse_args()
    main(args.results, args.output_dir)
