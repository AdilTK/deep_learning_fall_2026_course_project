#!/bin/bash
#SBATCH --job-name=run_m
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH -t 02:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# Checkpoint selection (CPU) and, with MERGE=1 (E2), the CPU merge of the chosen adapter into the base model for E3.
# EXP=E1|E2|E3 SIZE=4B|9B. No GPU needed; set SBATCH_PARTITION to a CPU partition if your cluster has one.
PVQ_VENV=${PVQ_VENV:-.venv-infer}
source scripts/slurm/common.sh
python scripts/select_checkpoint.py --exp $EXP --size $SIZE
if [ "${MERGE:-0}" = 1 ]; then python scripts/merge.py --size $SIZE; fi
echo "end=$(date)"
