#!/bin/bash
#SBATCH --job-name=run_j
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# Phase 2 judge: one Qwen3.6-27B engine (BF16 ~54 GB, one H100) over every PathVQA prediction file not judged yet
# (8 files x 3,357 answers ~ 10-20 min).
PVQ_VENV=${PVQ_VENV:-.venv-infer}
source scripts/slurm/common.sh
python scripts/judge.py --phase 2 work/predictions/baseline/*_pathvqa_test.jsonl work/predictions/test/*_pathvqa_test.jsonl
echo "end=$(date)"
