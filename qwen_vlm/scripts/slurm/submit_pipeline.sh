#!/bin/bash
# Submit the whole Phase 2 pipeline as SLURM dependencies (run from the repo root, or use `make pipeline`).
# Per model size, one lane of afterok-chained jobs (<= 2 GPUs at a time per lane, 4 in total):
#   E2 train -> E2 validate -> E2 select + merge -> E1 train -> E1 validate -> E1 select
#   -> E3 train -> E3 validate -> E3 select -> tests (E1, E2, E3)
# plus the baselines (4 x 1 GPU), and the judge after everything.
# Usage: bash scripts/slurm/submit_pipeline.sh [4B 9B]
set -euo pipefail
mkdir -p logs/slurm
SIZES=(${@:-4B 9B})
last=""
sub() {  # sub VARS... -- SCRIPT: submit after $last, set $last to the new job id
    local vars=() ; while [ "$1" != "--" ]; do vars+=("$1"); shift; done; shift
    last=$(env "${vars[@]}" sbatch --parsable ${last:+--dependency=afterok:$last} "$1")
    echo "${vars[*]} $(basename $1) -> $last"
}
S=scripts/slurm
ends=()
last=""; sub -- $S/baseline.sbatch; ends+=($last)
for size in "${SIZES[@]}"; do
    last=""
    for exp in E2 E1 E3; do
        sub EXP=$exp SIZE=$size -- $S/train.sbatch
        sub EXP=$exp SIZE=$size -- $S/validate.sbatch
        sub EXP=$exp SIZE=$size MERGE=$([ $exp = E2 ] && echo 1 || echo 0) -- $S/select.sbatch
    done
    for exp in E1 E2 E3; do sub EXP=$exp SIZE=$size -- $S/test.sbatch; done
    ends+=($last)
done
last=$(IFS=:; echo "${ends[*]}")
sub -- $S/judge.sbatch
