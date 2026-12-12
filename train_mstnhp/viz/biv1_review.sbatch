#!/bin/bash
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --job-name=biv_review
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
stage=train
source "${BIV1_ENV:-/project/jun/ccchukw2/envs/biv1-job-env.sh}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -u train_mstnhp/viz/biv1_review.py "$1" "$2" "${SLURM_ARRAY_TASK_ID:-0}"
if [[ "$1" != fit ]]; then
    python - "$2" <<'PY'
from pathlib import Path
import sys, zipfile
folder = Path(sys.argv[1])
with zipfile.ZipFile(folder.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as bundle:
    for f in folder.rglob('*'):
        if f.suffix in ('.csv','.pdf') or f.name == 'bands.npz':
            bundle.write(f, f.relative_to(folder.parent))
print(folder.with_suffix('.zip'))
PY
fi
