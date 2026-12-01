#!/bin/bash
#SBATCH --job-name=run_z
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH -t 12:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# Phase 1: every zero-shot model on PathMMU test + PathVQA test. GPU i runs every model on shard i, one after another
# (thinking variants first, as they take longest), so the four GPUs finish together. Took 4.6 h on 4 H100s.
# Submit: make zeroshot   (SMOKE=1: 20 questions per benchmark per model)
PVQ_VENV=${PVQ_VENV:-.venv-infer}
source scripts/slurm/common.sh
MODELS=(${MODELS:-qwen35_9b_think qwen35_4b_think patho_r1_7b qwen35_9b qwen35_4b})
LIMIT=${SMOKE:+--limit 20 --tag _smoke}
for g in 0 1 2 3; do
  (
    for m in "${MODELS[@]}"; do
      CUDA_VISIBLE_DEVICES=$(echo $CUDA_VISIBLE_DEVICES | cut -d, -f$((g + 1))) \
      VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT/g$g-$m TRITON_CACHE_DIR=$TRITON_CACHE_DIR/g$g-$m \
        python scripts/run_zeroshot.py --config zeroshot/$m --shard $g --nshards 4 $LIMIT > logs/zeroshot_${m}_shard$g.log 2>&1
      echo "gpu$g $m exit=$? $(date)"
    done
  ) &
done
wait
echo "end=$(date)"
