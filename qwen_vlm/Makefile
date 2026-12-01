# One-command targets. GPU steps go through the SLURM wrappers in scripts/slurm/ when sbatch is available (SLURM=1),
# otherwise they run locally on the current machine (SLURM=0). CPU steps always run locally.
#   make train EXP=E1 SIZE=4B      make validate EXP=E1 SIZE=4B      make select EXP=E1 SIZE=4B
# Set SBATCH_ACCOUNT / SBATCH_PARTITION / SBATCH_QOS in the environment for your cluster.

SHELL := /bin/bash
UV ?= uv
PYTHON ?= python3.12
SLURM ?= $(shell command -v sbatch >/dev/null 2>&1 && echo 1 || echo 0)
EXP ?= E1
SIZE ?= 4B
TRAIN_PY := .venv-train/bin/python
INFER_PY := .venv-infer/bin/python
DEV_PY := $(shell [ -x .venv-dev/bin/python ] && echo .venv-dev/bin/python || echo $(PYTHON))
SAMPLE_ENV := PVQ_DATA_DIR=$(CURDIR)/work/sample_data PVQ_WORK_DIR=$(CURDIR)/work/smoke PVQ_RESULTS_DIR=$(CURDIR)/work/smoke/results
export PYTHONPATH := $(CURDIR)/src

ZEROSHOT := qwen35_9b_think qwen35_4b_think patho_r1_7b qwen35_9b qwen35_4b
SBATCH = mkdir -p logs/slurm && sbatch

.PHONY: help setup-train setup-infer setup-dev data download-models sample-data zeroshot zeroshot-judge \
        zeroshot-score baseline train validate select merge test-infer eval judge score pipeline export tables \
        figures judge-sheet results release-assets test lint format smoke smoke-gpu clean

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/' | column -t -s $$'\t'

# ---------------------------------------------------------------- environments
setup-train:  ## training env (.venv-train, with tilelang) + flash-attn / causal-conv1d built for H100
	$(UV) venv --python 3.12 .venv-train
	$(UV) pip install --python $(TRAIN_PY) -r requirements-train.txt
	$(UV) pip install --python $(TRAIN_PY) --no-deps -e .
	@if [ "$(SLURM)" = 1 ]; then $(SBATCH) scripts/slurm/build_train_env.sbatch; \
	 else PVQ_VENV=.venv-train bash scripts/build_cuda_extensions.sh; fi

setup-infer:  ## inference env (.venv-infer: vLLM, swift infer, judge; no tilelang)
	$(UV) venv --python 3.12 .venv-infer
	$(UV) pip install --python $(INFER_PY) -r requirements-infer.txt
	$(UV) pip uninstall --python $(INFER_PY) tilelang || true
	$(UV) pip install --python $(INFER_PY) --no-deps -e .

setup-dev:  ## CPU env for tests and lint (.venv-dev)
	$(UV) venv --python 3.12 .venv-dev
	$(UV) pip install --python .venv-dev/bin/python -r requirements-dev.txt
	$(UV) pip install --python .venv-dev/bin/python --no-deps -e .

# ---------------------------------------------------------------- data
data:  ## download the pinned dataset revisions (login node) and build the JSONL + image files
	$(INFER_PY) scripts/download_data.py --zeroshot
	$(INFER_PY) scripts/prepare_data.py --zeroshot

download-models:  ## Qwen3.5-4B/9B, Patho-R1-7B, Qwen3.6-27B -> models/
	$(INFER_PY) scripts/download_data.py --models

sample-data:  ## build the data files from the committed sample into work/sample_data (no download)
	$(SAMPLE_ENV) $(DEV_PY) scripts/prepare_data.py --sample --zeroshot

# ---------------------------------------------------------------- Phase 1: zero-shot
zeroshot:  ## all 5 zero-shot models on PathMMU + PathVQA test (4 GPUs)
ifeq ($(SLURM),1)
	$(SBATCH) scripts/slurm/zeroshot.sbatch
else
	for m in $(ZEROSHOT); do for s in 0 1 2 3; do $(INFER_PY) scripts/run_zeroshot.py --config zeroshot/$$m --shard $$s; done; done
endif

zeroshot-judge:  ## judge the zero-shot open-ended answers (4 x 1 GPU)
ifeq ($(SLURM),1)
	$(SBATCH) scripts/slurm/judge_zeroshot.sbatch
else
	for s in 0 1 2 3; do $(INFER_PY) scripts/judge.py --phase 1 --shard $$s; done
endif

zeroshot-score:  ## score Phase 1 -> results/phase1/summary.json
	$(DEV_PY) scripts/score_zeroshot.py

# ---------------------------------------------------------------- Phase 2: LoRA E1 / E2 / E3
baseline:  ## Qwen3.5-4B/9B baselines on both test sets (4 x 1 GPU)
ifeq ($(SLURM),1)
	$(SBATCH) scripts/slurm/baseline.sbatch
else
	for s in 4B 9B; do for d in pathmmu pathvqa; do $(INFER_PY) scripts/infer.py baseline --size $$s --dataset $$d; done; done
endif

train:  ## one LoRA run: make train EXP=E1 SIZE=4B (2 GPUs; E3 needs `make select EXP=E2` first)
ifeq ($(SLURM),1)
	EXP=$(EXP) SIZE=$(SIZE) $(SBATCH) scripts/slurm/train.sbatch
else
	$(TRAIN_PY) scripts/train.py --exp $(EXP) --size $(SIZE)
endif

validate:  ## validation inference for every checkpoint of a run (1-GPU array, 2 at a time)
ifeq ($(SLURM),1)
	EXP=$(EXP) SIZE=$(SIZE) $(SBATCH) scripts/slurm/validate.sbatch
else
	for i in $$(seq 0 11); do $(INFER_PY) scripts/infer.py val --exp $(EXP) --size $(SIZE) --index $$i; done
endif

select:  ## choose the checkpoint of a run (CPU); for E2 also merges it into the base model for E3
ifeq ($(SLURM),1)
	EXP=$(EXP) SIZE=$(SIZE) MERGE=$(if $(filter E2,$(EXP)),1,0) $(SBATCH) scripts/slurm/select.sbatch
else
	$(INFER_PY) scripts/select_checkpoint.py --exp $(EXP) --size $(SIZE)
	$(if $(filter E2,$(EXP)),$(INFER_PY) scripts/merge.py --size $(SIZE))
endif

merge:  ## merge the chosen E2 adapter: make merge SIZE=4B (CPU)
	$(INFER_PY) scripts/merge.py --size $(SIZE)

test-infer:  ## chosen checkpoint of one run on both test sets: make test-infer EXP=E1 SIZE=4B
ifeq ($(SLURM),1)
	EXP=$(EXP) SIZE=$(SIZE) $(SBATCH) scripts/slurm/test.sbatch
else
	for d in pathmmu pathvqa; do $(INFER_PY) scripts/infer.py test --exp $(EXP) --size $(SIZE) --dataset $$d; done
endif

eval:  ## test inference for all six chosen checkpoints (12 x 1 GPU)
	for e in E1 E2 E3; do for s in 4B 9B; do $(MAKE) --no-print-directory test-infer EXP=$$e SIZE=$$s; done; done

judge:  ## LLM judge on every PathVQA baseline/test prediction file (1 GPU)
ifeq ($(SLURM),1)
	$(SBATCH) scripts/slurm/judge.sbatch
else
	$(INFER_PY) scripts/judge.py --phase 2 work/predictions/baseline/*_pathvqa_test.jsonl work/predictions/test/*_pathvqa_test.jsonl
endif

score:  ## score all baseline + test predictions -> results/scores/*.json
	$(DEV_PY) scripts/score.py work/predictions/baseline/*.jsonl work/predictions/test/*.jsonl

pipeline:  ## submit all of Phase 2 as one SLURM dependency chain (baselines, 6 runs, tests, judge)
	bash scripts/slurm/submit_pipeline.sh

# ---------------------------------------------------------------- results
export:  ## per-question CSVs, training logs, validation scores -> results/
	$(DEV_PY) scripts/export_results.py

tables:  ## results/tables/*.{csv,md,png} from results/scores + results/phase1
	$(DEV_PY) scripts/make_tables.py

figures:  ## results/figures/{loss_curves,val_scores}.png from results/training
	$(DEV_PY) scripts/make_figures.py

judge-sheet:  ## 150-row human validation sheet for the judge (or: make judge-sheet ARGS=--agreement)
	$(DEV_PY) scripts/make_judge_sheet.py $(ARGS)

results: score export tables figures  ## everything in results/ after the GPU steps

release-assets:  ## zip the six chosen adapters for the GitHub release (-> release/ or $$PVQ_RELEASE_DIR)
	$(DEV_PY) scripts/package_adapters.py

# ---------------------------------------------------------------- quality
test:  ## pytest (CPU only, uses data/sample)
	$(DEV_PY) -m pytest

lint:  ## ruff lint + format check
	$(DEV_PY) -m ruff check .
	$(DEV_PY) -m ruff format --check .

format:  ## ruff autofix + format
	$(DEV_PY) -m ruff check --fix .
	$(DEV_PY) -m ruff format .

smoke: sample-data  ## CPU smoke run on the sample: data files + the exact train/infer commands (dry run)
	$(SAMPLE_ENV) $(DEV_PY) scripts/train.py --exp E1 --size 4B --dry-run
	$(SAMPLE_ENV) $(DEV_PY) scripts/infer.py baseline --size 4B --dataset pathvqa --dry-run

smoke-gpu: sample-data  ## GPU smoke run on the sample: 4B baseline inference + scoring (1 GPU)
ifeq ($(SLURM),1)
	$(SBATCH) scripts/slurm/smoke.sbatch
else
	for d in pathmmu pathvqa; do $(SAMPLE_ENV) $(INFER_PY) scripts/infer.py baseline --size 4B --dataset $$d; done
	$(SAMPLE_ENV) $(INFER_PY) scripts/score.py work/smoke/predictions/baseline/*.jsonl
endif

clean:  ## remove caches (not data, outputs or work/)
	rm -rf .pytest_cache .ruff_cache && find . -name __pycache__ -prune -exec rm -rf {} +
