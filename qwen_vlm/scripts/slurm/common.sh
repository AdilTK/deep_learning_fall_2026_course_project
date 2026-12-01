# Sourced by every sbatch wrapper. No paths are hard-coded: everything is relative to the repository root.
#   PVQ_ROOT          repository root (default: the directory sbatch was called from, i.e. via the Makefile)
#   PVQ_VENV          Python environment to put on PATH (each wrapper sets its default: .venv-train / .venv-infer)
#   PVQ_CUDA_MODULE   environment module with the full CUDA toolkit for training (default CUDA/13.0.0; "" to skip)
# Account / partition / QOS: use sbatch's own environment variables (SBATCH_ACCOUNT, SBATCH_PARTITION, SBATCH_QOS).
set -euo pipefail
export PVQ_ROOT=${PVQ_ROOT:-$SLURM_SUBMIT_DIR}
cd "$PVQ_ROOT"
export PATH="$PVQ_ROOT/$PVQ_VENV/bin:$PATH" PYTHONPATH="$PVQ_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} VLLM_NO_USAGE_STATS=1
mkdir -p logs
# Own vLLM/Triton compile caches per job on node-local /dev/shm: concurrent engines sharing the default caches on a
# network home directory hang at start-up.
export VLLM_CACHE_ROOT=/dev/shm/$USER-vllm-$SLURM_JOB_ID TRITON_CACHE_DIR=/dev/shm/$USER-triton-$SLURM_JOB_ID
trap 'rm -rf "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"' EXIT
# FlashInfer JIT kernels: one cache per node. Its ninja deps include the node's /usr/local/cuda headers, whose mtimes
# differ between nodes, so one shared cache was rebuilt (~30 min) whenever a job ran on another node. A per-job copy
# recompiles everything too.
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/flashinfer_per_node/$(hostname -s)}
echo "job=$SLURM_JOB_ID${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID} gpus=${CUDA_VISIBLE_DEVICES:-none} start=$(date)"

# After `timeout` kills swift, vLLM's EngineCore child survives and keeps the GPU memory, so a retry fails. Kill every
# other process in this job step's cgroup (only this job's processes are in it).
kill_leftovers() {
    local cg=/sys/fs/cgroup$(cut -d: -f3 /proc/$$/cgroup)
    for p in $(cat "$cg/cgroup.procs"); do [ "$p" = $$ ] || kill -9 "$p" 2>/dev/null || true; done
    sleep 15
}

# with_retry LOG CMD...: run CMD with a 90-min timeout (a hung engine must not burn the job's limit), one retry.
with_retry() {
    local log=$1; shift
    for try in 1 2; do
        timeout "${PVQ_TIMEOUT:-90m}" "$@" > "$log.try$try" 2>&1 && return 0
        echo "try $try failed (exit $?) $(date); see $log.try$try"
        kill_leftovers
    done
    return 1
}
