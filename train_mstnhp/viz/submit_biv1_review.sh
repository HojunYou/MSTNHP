#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export BIV1_ENV=${BIV1_ENV:-/project/jun/ccchukw2/envs/biv1-job-env.sh}
job=train_mstnhp/viz/biv1_review.sbatch
base=train_mstnhp/evaluation_results/biv1_review
check() { [[ -s "$1" ]] || { echo "Missing $1" >&2; exit 1; }; }
check "$BIV1_ENV"
check train_mstnhp/data/bistpp_bivariate_1/train.pkl
check train_mstnhp/data/10388_22960129303552_250902-124406/models/saved_model
check train_mstnhp/data/biv1_replicates/rep_001/test.pkl
for rep in $(seq 1 50); do
    printf -v d 'train_mstnhp/checkpoints/biv1_replicates/rep_%03d' "$rep"
    check "$d/completed.json"
    check "$d/train.yaml"
done
mkdir -p "$base"
out=$(mktemp -d "$base/run_XXXXXXXX")
mkdir "$out"/{point2,point3}
echo "Results: $out"
sbatch "$job" scan "$out/point3"
arr=$(sbatch --parsable --array=1-50 "$job" fit "$out/point2")
echo "Bands array $arr"
sbatch --dependency="afterok:${arr%%;*}" --kill-on-invalid-dep=yes "$job" summary "$out/point2"
