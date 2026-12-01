#!/bin/bash
#SBATCH --job-name=run_j
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/slurm/%x_%A_%a.out
# Phase 1 judge: Qwen3.6-27B, 4 array tasks x 1 GPU, each judging a quarter of the open-ended answers (~5 min each).
PVQ_VENV=${PVQ_VENV:-.venv-infer}
source scripts/slurm/common.sh
python scripts/judge.py --phase 1 --shard $SLURM_ARRAY_TASK_ID > logs/judge_zeroshot_shard$SLURM_ARRAY_TASK_ID.log 2>&1
echo "end=$(date)"
