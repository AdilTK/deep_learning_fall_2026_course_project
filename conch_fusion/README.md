# Pathology VQA Project

This repository contains the CONCH fusion experiments for pathology visual question answering. The four-block head uses the question to attend to image regions. On PathVQA it predicts a short answer from the training vocabulary. On PathMMU it scores the answer choices provided with each question. The team's Qwen experiments are maintained separately.

## Results

| Model | PathVQA exact match | PathMMU option accuracy |
| --- | ---: | ---: |
| Text only | 47.89% | 35.62% |
| Global image and text | 56.88% | 50.64% |
| Four-block token fusion | 63.45% | 54.42% |
| Five-view ensemble | **63.76%** | — |
| Last-two-text-block tuning | — | **54.94%** |

The ensemble answered 4,284 of 6,719 PathVQA questions correctly. The text-tuned model answered 640 of 1,165 questions correctly on the project’s PathMMU test split. [Main results](results/metrics.csv) · [All 33 CONCH runs](results/all_runs.csv) · [Results plot](results/test_accuracy.png) · [Paired comparisons](results/paired_comparisons.csv)

## Training hardware

The CONCH experiments ran on a MacBook Pro with an Apple M5 Pro (18-core CPU, 20-core GPU) and 48 GB of unified memory. Training used the Apple GPU through PyTorch’s MPS backend.

## Setup

Use Python 3.12, Git and Make. Run the following from this folder.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
make setup
```

Request access to the [CONCH encoder](https://huggingface.co/MahmoodLab/CONCH) with your Hugging Face account. Once approved, sign in and download the encoder and data. The data command fetches the pinned [project dataset](https://huggingface.co/datasets/nursultandev/pathmmu-pathvqa), verifies the shards and writes each split under `data/`.

```sh
hf auth login
make encoder
make data DATASET=all
```

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| PathVQA | 19,654 | 6,253 | 6,719 |
| PathMMU (project split) | 8,392 | 704 | 1,165 |

For one dataset, use `make data DATASET=pathvqa` or `make data DATASET=pathmmu`. PathVQA uses 3,225 training answers and counts test answers outside that vocabulary as incorrect. The six validation questions that share a training image are excluded.

## Train and evaluate

Train a four-block head and evaluate its validation-selected checkpoint. Substitute `pathmmu` to train the multiple-choice model. Features are cached on first use. The default seed is 0.

```sh
make train DATASET=pathvqa
make evaluate DATASET=pathvqa
```

To train a text-only or global-fusion baseline, use `make train-baseline DATASET=pathvqa MODEL=text`, then `make evaluate-baseline DATASET=pathvqa MODEL=text`. Both commands accept either dataset and `MODEL=text` or `MODEL=global`.

After training the four-block head for the corresponding dataset, run the additional experiment.

| Experiment | Train | Evaluate |
| --- | --- | --- |
| PathVQA five-view ensemble | `make train-ensemble` | `make evaluate-selected DATASET=pathvqa ARGS="--checkpoint runs/ensemble/pathvqa/selection.json"` |
| PathMMU text-block tuning | `make train-text` | `make evaluate-selected DATASET=pathmmu ARGS="--checkpoint runs/text-tuning/pathmmu/best.pt"` |

Training writes selected weights and epoch logs under `runs/`. Evaluation writes `metrics.json` and one prediction per question. To use another directory, pass `ARGS="--run-dir /path/to/run"`. See `scripts/` for the individual commands and `configs/` for the training settings.

## Published checkpoints

The public release includes the two PathVQA inference heads, the PathVQA ensemble settings, and the PathMMU four-block inference head. [Model checkpoints on Hugging Face](https://huggingface.co/nursultandev/pathology-vqa-conch-fusion)

After setting up the encoder and data, download the pinned release and evaluate both datasets.

```sh
hf download nursultandev/pathology-vqa-conch-fusion --revision efe32dd640ca1c59b86b6e1a860ba8973bc1ed3d --local-dir checkpoints/hub
make evaluate-selected DATASET=pathvqa ARGS="--checkpoint checkpoints/hub/pathvqa_ensemble.json"
make evaluate DATASET=pathmmu ARGS="--checkpoint checkpoints/hub/pathmmu_four_block_token_fusion.pt"
```

Use the `public_release` section of the [checkpoint manifest](checkpoints/manifest.json) to verify the downloaded files. The public exports contain inference weights. The original training checkpoints also contain optimizer state and have their own checksums under `selected_checkpoints`.

## Original checkpoints

The project ZIP includes these four trained models in `checkpoints/`. The [checkpoint manifest](checkpoints/manifest.json) records their selected epochs and SHA-256 checksums.

| Checkpoint file | Role |
| --- | --- |
| `pathvqa_four_block_token_fusion.pt` | Four-block fusion model and first component of the PathVQA ensemble |
| `pathvqa_five_view_classifier.pt` | Second ensemble component, using the full image and four corner crops |
| `pathmmu_four_block_token_fusion.pt` | Four-block fusion model used as the starting point for PathMMU text tuning |
| `pathmmu_token_fusion_text_tuned.pt` | Selected PathMMU model after fine-tuning the final two CONCH text blocks |

```sh
make evaluate-selected DATASET=pathvqa
make evaluate-selected DATASET=pathmmu
```

The complete PathMMU text-tuned checkpoint stays in the local project because it contains two modified CONCH layers. Its manifest entry is marked `local_only`. [CONCH terms](https://huggingface.co/MahmoodLab/CONCH#license-and-terms-of-use)

## Project files

- `src/pathology_vqa/` contains the encoders, heads, training and scoring.
- `configs/` and `scripts/` contain the settings and command-line entry points.
- `results/` contains the recorded scores, timing, plot and training logs.
- [The results notebook](notebooks/results.ipynb) recreates the plot from the CSV.
- `tests/` covers the data split, answer scoring, model, checkpoint and ensemble utilities.

Run `make test` for the unit tests and `make lint` for Ruff’s lint and formatting checks.

The encoder is described by [Lu et al.](https://doi.org/10.1038/s41591-024-02856-4). Dataset references are [PathVQA](https://doi.org/10.18653/v1/2021.acl-short.90) and [PathMMU](https://doi.org/10.1007/978-3-031-73033-7_4).
