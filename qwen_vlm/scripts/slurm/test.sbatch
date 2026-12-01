#!/bin/bash
#SBATCH --job-name=run_e
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH -t 04:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/slurm/%x_%A_%a.out
# Final evaluation of one run's chosen checkpoint: array task 0 = PathMMU test, 1 = PathVQA test. EXP, SIZE.
PVQ_VENV=${PVQ_VENV:-.venv-infer}
source scripts/slurm/common.sh
DS=(pathmmu pathvqa); ds=${DS[$SLURM_ARRAY_TASK_ID]}
with_retry logs/test_${EXP}_${SIZE}_$ds.log python scripts/infer.py test --exp $EXP --size $SIZE --dataset $ds
echo "end=$(date)"
