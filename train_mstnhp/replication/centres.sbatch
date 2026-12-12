#!/bin/bash
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --job-name=biv_centres
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
stage=train
source "${BIV1_ENV:-/project/jun/ccchukw2/envs/biv1-job-env.sh}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
case "${1:?specify score or summary}" in
    score) python -u train_mstnhp/replication/centre_study.py --replicate "$SLURM_ARRAY_TASK_ID" --run "$2" ;;
    summary) python -u train_mstnhp/replication/centre_summary.py --replicates "$3" --run "$2" ;;
    *) exit 2 ;;
esac
