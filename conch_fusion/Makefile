PYTHON ?= python
DATASET ?= pathvqa
ARGS ?=
export PYTHONPATH := src

.PHONY: setup data encoder train evaluate evaluate-selected test lint format

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) scripts/prepare_data.py --dataset $(DATASET) $(ARGS)

encoder:
	$(PYTHON) scripts/download_encoder.py $(ARGS)

train:
	$(PYTHON) scripts/train_fusion.py --dataset $(DATASET) $(ARGS)

evaluate:
	$(PYTHON) scripts/evaluate_fusion.py --dataset $(DATASET) $(ARGS)

evaluate-selected:
	$(PYTHON) scripts/evaluate_selected.py --dataset $(DATASET) $(ARGS)

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src scripts tests notebooks
	$(PYTHON) -m ruff format --check src scripts tests notebooks

format:
	$(PYTHON) -m ruff check --fix src scripts tests notebooks
	$(PYTHON) -m ruff format src scripts tests notebooks

.PHONY: train-ensemble train-text train-baseline evaluate-baseline
MODEL ?= global

train-ensemble:
	$(PYTHON) scripts/train_ensemble.py $(ARGS)

train-text:
	$(PYTHON) scripts/train_text_tuning.py $(ARGS)

train-baseline:
	$(PYTHON) scripts/run_baseline.py train --dataset $(DATASET) --model $(MODEL) $(ARGS)

evaluate-baseline:
	$(PYTHON) scripts/run_baseline.py evaluate --dataset $(DATASET) --model $(MODEL) $(ARGS)
