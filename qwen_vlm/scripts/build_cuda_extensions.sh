#!/bin/bash
# Build the two CUDA extensions of the training environment from source, against its torch (CUDA 13.0).
# nvcc must match torch.version.cuda (13.0): load the full toolkit module (PVQ_CUDA_MODULE, default CUDA/13.0.0).
set -euo pipefail
VENV=${PVQ_VENV:-.venv-train}
if [ -n "${PVQ_CUDA_MODULE-CUDA/13.0.0}" ] && command -v module >/dev/null 2>&1; then
    set +u; module load ${PVQ_CUDA_MODULE-CUDA/13.0.0}; set -u
    export CUDA_HOME=${EBROOTCUDA:-${CUDA_HOME:-}}
fi
# flash-attn ignores TORCH_CUDA_ARCH_LIST and builds 5 GPU architectures by default (hit a 4 h limit); H100 only:
export TORCH_CUDA_ARCH_LIST="9.0" FLASH_ATTN_CUDA_ARCHS="90" MAX_JOBS=${MAX_JOBS:-32} NVCC_THREADS=2
export TMPDIR=${TMPDIR:-/tmp}/build-$$; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
UV="${UV:-uv} pip install --python $VENV/bin/python --no-build-isolation"
$UV "causal-conv1d @ git+https://github.com/Dao-AILab/causal-conv1d@cd81f0413cad2fc1e6f17e785ac39f59aae690cd"
$UV "flash-attn==2.8.3"
$VENV/bin/python -c "import causal_conv1d, flash_attn, fla; print('CUDA extensions ok, flash-attn', flash_attn.__version__)"
