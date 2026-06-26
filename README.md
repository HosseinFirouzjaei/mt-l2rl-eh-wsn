# MT-L2RL — Multi-Task Lifelong RL for EH-WSN (CSC Mahti package)

Official simulation code for:

> H. M. Firouzjaei, R. Scaciota and S. Samarakoon, **"Multi-Task Lifelong
> Reinforcement Learning for Wireless Sensor Networks,"** 2025 IEEE 36th
> International Symposium on Personal, Indoor and Mobile Radio Communications
> (PIMRC), Istanbul, Türkiye, 2025, pp. 1–6.
> doi: [10.1109/PIMRC62392.2025.11274611](https://doi.org/10.1109/PIMRC62392.2025.11274611)

Multi-Task Lifelong Reinforcement Learning (**MT-L2RL**) for an
energy-harvesting wireless sensor network. A single network domain (fixed
`N = 2`) is exposed to **four sequential tasks** that differ in their traffic,
channel, and harvesting statistics. The agent solves them one at a time,
transferring knowledge forward through a shared low-rank basis. Two baselines
are included: **PG-RL** (PPO from scratch per task) and a model-based
**Lyapunov** controller.

This package runs the experiment as a SLURM batch job on CSC Mahti and produces
**Figure 1**, which shows that MT-L2RL starts a new task at a higher reward and
converges faster than learning from scratch.

## Quick start (Mahti)

```bash
# from the package directory on Mahti
sbatch run.sh
squeue -u $USER                 # check the job
tail -f mtl2rl_<jobid>.out      # live log
```

The job loads `python-data` (provides numpy, torch, matplotlib, scipy,
scikit-learn — no pip install needed). Results (a pickle) are written to
`results/`, the figure (PDF + SVG) to `figures/`.

Adjust the SLURM header in `run.sh` for your allocation:
`--account=...`, `--partition=...`, `--time=...`, `--cpus-per-task=...`,
`--mem=...`.

## Run locally

```bash
pip install -r requirements.txt
python experiment_runner.py --n-seeds 5 --output-dir results
python plot_figure1.py --results results/results.pkl --output-dir figures
```

## What the job does

1. **Experiment** — `experiment_runner.py`, 5 seeds, four sequential tasks on
   one domain (`N = 2`). Methods: MT-L2RL, PG-RL, Lyapunov. Records the
   per-iteration training reward of MT-L2RL and PG-RL for every task, plus the
   mean reward of the Lyapunov controller per task.
2. **Figure 1** — `plot_figure1.py` draws four per-task panels: MT-L2RL vs
   PG-RL learning curves (mean ± std over seeds) and the Lyapunov reference
   line.

## The method (MT-L2RL)

- **Shared DeepSets backbone** (`deepsets_nets.py`): permutation-invariant
  across the `N + 1` sensor nodes; the same feature extractor, policy head, and
  critic are reused for every task.
- **Anchored low-rank warm-start** (`mt_l2rl.py`): the trained head of the
  previous task is kept as an anchor, and a single shared rank-`r` basis models
  the task-to-task *residual*, `theta_warm = theta_carry + Xi · v_prev`. The
  residual coefficients are recovered with a scale-robust weighted LASSO and the
  warm-start residual is bounded to a small trust radius (dormant in normal
  operation; guards against a rare pathological prediction). If the basis
  predicts nothing, the warm-start falls back to plain carry-over.
- **Best-policy keeping**: local PPO keeps the best iterate it sees and restores
  it at the end, using only rewards already collected (no extra environment
  interaction). This removes the occasional late-training collapse into a
  queue-starving policy.

## Honest note on robustness

Report across all 5 seeds (mean / std) rather than selecting a favourable seed.
MT-L2RL's consistent, defensible advantage is a better starting point on each
new task and faster convergence; the final converged reward is comparable to
PG-RL given enough iterations.

## Files

| file | role |
|---|---|
| `mt_l2rl.py` | MT-L2RL agent (shared low-rank basis warm-start, bounded, best-policy keeping) |
| `experiment_runner.py` | single-domain, 4-task, 3-method experiment |
| `pg_rl_ds.py`, `lyapunov_controller.py` | baselines |
| `eh_wsn_env.py`, `deepsets_nets.py` | environment + permutation-invariant nets |
| `plot_figure1.py` | Figure 1 (per-task training trajectories) |
| `run.sh` | SLURM batch driver for Mahti |
| `requirements.txt` | Python dependencies |

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{firouzjaei2025multitask,
  author    = {Firouzjaei, H. M. and Scaciota, R. and Samarakoon, S.},
  title     = {Multi-Task Lifelong Reinforcement Learning for Wireless Sensor Networks},
  booktitle = {2025 IEEE 36th International Symposium on Personal, Indoor and Mobile Radio Communications (PIMRC)},
  address   = {Istanbul, T\"{u}rkiye},
  year      = {2025},
  pages     = {1--6},
  doi       = {10.1109/PIMRC62392.2025.11274611}
}
```
