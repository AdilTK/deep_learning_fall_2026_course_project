#!/bin/bash
#SBATCH --job-name=run_i
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/slurm/%x_%A_%a.out
# Phase 2 baselines: task 0/1 = 4B on PathMMU/PathVQA test, 2/3 = 9B. One vLLM engine per job.
PVQ_VENV=${PVQ_VENV:-.venv-infer}
source scripts/slurm/common.sh
SIZES=(4B 4B 9B 9B); DS=(pathmmu pathvqa pathmmu pathvqa)
i=$SLURM_ARRAY_TASK_ID
with_retry logs/baseline_${SIZES[$i]}_${DS[$i]}.log python scripts/infer.py baseline --size ${SIZES[$i]} --dataset ${DS[$i]}
echo "end=$(date)"
