#!/bin/bash
# From repository root: bash train_mstnhp/replication/submit_centres.sh v1 50
set -euo pipefail
run=${1:-v1}
n=${2:-50}
[[ $run =~ ^[a-zA-Z_][a-zA-Z_0-9]*$ && $n =~ ^[1-9][0-9]*$ && $n -ge 2 ]] || exit 2
job=train_mstnhp/replication/centres.sbatch
out=train_mstnhp/evaluation_results/biv1_centres_v2/$run
if [[ -e $out ]]; then
    echo "Existing run $out. Use a new label or resubmit only missing tasks." >&2
    exit 1
fi
for ((r=1; r<=n; r++)); do
    printf -v rep 'rep_%03d' "$r"
    for f in train_mstnhp/data/biv1_replicates/"$rep"/{test.pkl,generation.json} \
             train_mstnhp/checkpoints/biv1_replicates/"$rep"/{train.yaml,completed.json}; do
        [[ -s $f ]] || { echo "Missing $f" >&2; exit 1; }
    done
done
array=$(sbatch --parsable --array="1-$n" "$job" score "$run")
echo "Scoring array $array"
sbatch --dependency="afterok:${array%%;*}" --kill-on-invalid-dep=yes "$job" summary "$run" "$n"
