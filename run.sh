#!/bin/bash
# =====================================================================
# MT-L2RL pipeline for CSC Mahti (SLURM batch job, CPU).
#
#   single-domain multi-task experiment (5 seeds, 3 methods)  ->  Figure 1
#
# Submit from the package directory:
#     sbatch run.sh
# Monitor:
#     squeue -u $USER              # queue status
#     tail -f mtl2rl_<jobid>.out   # live log
# Outputs: results/results.pkl  and  figures/Figure1.{pdf,svg}
#
# Adjust the SLURM header below for your allocation.
# =====================================================================
#SBATCH --account=project_2011970
#SBATCH --partition=small
#SBATCH --job-name=mtl2rl
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --output=mtl2rl_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

module load python-data

OUTDIR=results
FIGDIR=figures
mkdir -p "$OUTDIR" "$FIGDIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg

echo "[mahti] host=$(hostname)  cpus=${SLURM_CPUS_PER_TASK:-8}  start=$(date)"

# ---- 1. experiment: MT-L2RL, PG-RL, Lyapunov (single domain, 4 tasks, 5 seeds) ----
python experiment_runner.py \
    --n-seeds 5 --n-iter-mt 25 --n-iter-pg 40 \
    --steps-per-iter 256 --t-eval 500 \
    --v-lyap 1e8 \
    --output-dir "$OUTDIR"

# ---- 2. Figure 1 (per-task training trajectories) ----
python plot_figure1.py \
    --results    "$OUTDIR/results.pkl" \
    --output-dir "$FIGDIR"

echo "[mahti] Done at $(date). Results in $OUTDIR/, figure in $FIGDIR/."
