#!/bin/bash
#SBATCH --job-name=run_t
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH -t 24:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# One LoRA run on 2 GPUs (effective batch 2 x 8 x 2 = 32). EXP=E1|E2|E3 SIZE=4B|9B.
# Took 37 min (E2 4B) to 1 h 36 min (E1/E3 9B) on 2 H100s.
PVQ_VENV=${PVQ_VENV:-.venv-train}
source scripts/slurm/common.sh
# fla's gated-delta backward needs tilelang on Hopper. tilelang JIT-compiles with CUDA_HOME, and pip's nvcc does
# not match pip's CCCL headers, so load the full toolkit. /tmp is noexec on our compute nodes: TMPDIR on /dev/shm.
if [ -n "${PVQ_CUDA_MODULE-CUDA/13.0.0}" ]; then
    set +u; module load ${PVQ_CUDA_MODULE-CUDA/13.0.0}; set -u
    export CUDA_HOME=${EBROOTCUDA:-${CUDA_HOME:-}}
fi
export TMPDIR=/dev/shm/$USER-tmp-$SLURM_JOB_ID
mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"' EXIT
python scripts/train.py --exp $EXP --size $SIZE
echo "end=$(date)"
