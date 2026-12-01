#!/bin/bash
#SBATCH --job-name=run_k
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH -t 01:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# GPU smoke run on the committed sample (no full download): Qwen3.5-4B baseline inference on the PathMMU and PathVQA
# sample test sets (20 questions each) with the real Phase 2 settings, then scoring. Needs the 4B weights.
PVQ_VENV=${PVQ_VENV:-.venv-infer}
export PVQ_DATA_DIR=${PVQ_DATA_DIR:-$PWD/work/sample_data} PVQ_WORK_DIR=${PVQ_WORK_DIR:-$PWD/work/smoke}
export PVQ_RESULTS_DIR=${PVQ_RESULTS_DIR:-$PWD/work/smoke/results}
source scripts/slurm/common.sh
for ds in pathmmu pathvqa; do python scripts/infer.py baseline --size 4B --dataset $ds; done
python scripts/score.py $PVQ_WORK_DIR/predictions/baseline/*.jsonl
echo "end=$(date)"
