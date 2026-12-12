#!/bin/bash
#SBATCH --partition=batch
#SBATCH --job-name=pak_point5
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
stage=train
source "${BIV1_ENV:-/project/jun/ccchukw2/envs/biv1-job-env.sh}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -u train_mstnhp/evaluation/pakistan_point5.py
