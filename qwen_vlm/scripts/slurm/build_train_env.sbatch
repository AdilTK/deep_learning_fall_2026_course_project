#!/bin/bash
#SBATCH --job-name=run_b
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH -t 04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
# Build flash-attn 2.8.3 and causal-conv1d against .venv-train's torch 2.11 + CUDA 13.0 (called by make setup-train).
PVQ_VENV=${PVQ_VENV:-.venv-train}
source scripts/slurm/common.sh
bash scripts/build_cuda_extensions.sh
