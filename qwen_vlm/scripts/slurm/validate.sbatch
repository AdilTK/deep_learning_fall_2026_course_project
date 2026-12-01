#!/bin/bash
#SBATCH --job-name=run_s
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH --array=0-11%2
#SBATCH --output=logs/slurm/%x_%A_%a.out
# Validation inference for ONE checkpoint per array task (task i = i-th checkpoint by step), one vLLM engine per job:
# two engines in one job used ~330 GB host RAM and froze. Tasks past the last checkpoint exit at once.
# EXP=E1|E2|E3 SIZE=4B|9B. ~10-30 min per checkpoint (PathVQA val: 6,259 questions).
PVQ_VENV=${PVQ_VENV:-.venv-infer}
source scripts/slurm/common.sh
with_retry logs/val_${EXP}_${SIZE}_$SLURM_ARRAY_TASK_ID.log python scripts/infer.py val --exp $EXP --size $SIZE --index $SLURM_ARRAY_TASK_ID
echo "end=$(date)"
