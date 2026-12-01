# Pathology VQA with Qwen3.5: zero-shot evaluation and LoRA fine-tuning

Deep Learning course project (Fall 2026). We evaluate open vision-language models on two pathology visual question
answering (VQA) benchmarks and measure what parameter-efficient fine-tuning adds:

- **PathMMU**: multiple choice, 2–16 options, from five sources (PubMed, SocialPath, EduContent, PathCLS, Atlas).
- **PathVQA**: half yes/no questions, half open-ended questions about pathology images.

**Phase 1** benchmarks five model variants zero-shot, with greedy decoding and no harness: Qwen3.5-4B and Qwen3.5-9B,
each with thinking off and on, and the pathology-specialised reasoning model Patho-R1-7B. Plain Qwen3.5-9B with
thinking off is the best overall. Thinking mode costs far more compute and hurts yes/no answers. Patho-R1 is the
weakest overall, because it often answers yes/no questions with a description instead of "yes" or "no".

**Phase 2** fine-tunes Qwen3.5-4B and 9B with LoRA. All runs use the same hyperparameters, and checkpoints are chosen
on validation sets only:

- **E1**: LoRA on PathVQA.
- **E2**: LoRA on PathMMU.
- **E3**: LoRA on PathVQA, starting from the model with E2's adapter merged in (PathMMU, then PathVQA).

Each fine-tuned model is evaluated on both test sets, with 95% bootstrap confidence intervals. Open-ended answers are
graded by an LLM judge (Qwen3.6-27B) and also by exact match, token recall and token F1.

**Findings:**

- **Fine-tuning helps a lot on the dataset it was trained on.** PathMMU accuracy goes 65.8 → 84.3 (4B) and 73.6 → 84.9
  (9B). PathVQA total accuracy goes 44.5 → 68.2 (4B) and 45.1 → 70.1 (9B), with yes/no near 95%.
- **Much of the open-ended gain is answer format.** The tuned models learn PathVQA's terse answer style, and exact
  match rises from 4.0 to 34.4 for the 4B model.
- **There is no transfer between the two datasets.** PathMMU training does not help PathVQA, and the reverse is also
  true.
- **E3 equals E1 on PathVQA but keeps most of the PathMMU gain.** That makes E3 the best single model across both
  test sets.
- **The gap between 4B and 9B mostly closes after fine-tuning.**

## Results

**PathMMU test** (`pathmmu_trainable`, 1,165 questions): accuracy % with 95% bootstrap CI.

| Model | Baseline | E1: PathVQA | E2: PathMMU | E3: PathMMU → PathVQA |
|---|---|---|---|---|
| Qwen3.5-4B | 65.8 [63.0, 68.5] | 65.9 [63.1, 68.6] | **84.3** [82.1, 86.4] | 80.3 [78.0, 82.6] |
| Qwen3.5-9B | 73.6 [71.2, 76.1] | 70.4 [67.7, 73.1] | **84.9** [82.8, 86.9] | 81.0 [78.8, 83.2] |

**PathVQA test** (3,362 yes/no + 3,357 open-ended questions): %; 95% CIs are in `results/tables/phase2_pathvqa.csv`.
- **Total** = all 6,719 questions, with yes/no answers graded by matching and open-ended answers by the judge.
- **Judge** = open-ended accuracy as graded by Qwen3.6-27B.
- **Recall** = LLaVA-Med token recall on open-ended answers.

| Model | Setting | Total | Yes/no | Open: judge | Open: exact match | Open: token recall |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | Baseline | 44.5 | 74.9 | 14.1 | 4.0 | 6.6 |
| | E1: PathVQA | **68.2** | **94.2** | **42.1** | **34.4** | **40.2** |
| | E2: PathMMU | 43.4 | 71.5 | 15.3 | 4.7 | 7.8 |
| | E3: PathMMU → PathVQA | 67.9 | 93.9 | 41.9 | 33.9 | 40.0 |
| Qwen3.5-9B | Baseline | 45.1 | 72.1 | 18.0 | 6.2 | 8.8 |
| | E1: PathVQA | **70.1** | 94.7 | **45.4** | 36.3 | **42.8** |
| | E2: PathMMU | 43.7 | 67.8 | 19.7 | 6.1 | 9.9 |
| | E3: PathMMU → PathVQA | 70.0 | **94.7** | 45.2 | **36.9** | 42.8 |

**For context, published PathVQA results.** These are not strictly comparable, because the scoring and normalisation
differ.

| Model | Open-ended | Closed | Scoring |
|---|---|---|---|
| MUMC | 39.0 accuracy | 90.4 | answer picked from a fixed list |
| PA-LLaVA | 42.20 token recall | 92.51 | generative |
| LLaVA-Med | 39.60 token recall | 91.09 | generative |
| Ours (9B, E1) | 42.8 token recall | 94.7 | generative |

**Phase 1, zero-shot** (accuracy %; open-ended answers graded by the judge). The averages weight every question
equally, or the two benchmarks equally.

| Model | PathMMU (8,437) | PathVQA yes/no | PathVQA open | PathVQA overall | Avg / question | Avg / benchmark |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 64.8 | **73.0** | 14.6 | 43.8 | 55.5 | 54.3 |
| Qwen3.5-4B (thinking) | 65.9 | 63.9 | 14.7 | 39.3 | 54.1 | 52.6 |
| Qwen3.5-9B | 68.5 | 72.8 | 19.0 | **45.9** | **58.5** | **57.2** |
| Qwen3.5-9B (thinking) | **69.0** | 66.4 | 16.4 | 41.4 | 56.8 | 55.2 |
| Patho-R1-7B | 62.9 | 38.8 | **25.6** | 32.2 | 49.3 | 47.6 |

Phase 1 and Phase 2 numbers cannot be compared with each other. They use a different PathMMU test split, different
prompts, different output limits (2,048 vs 64 tokens) and a different inference stack. All tables, plots and
per-question data are in `results/` (see [Results files](#results-files)).

## Repository layout

```
src/pathvqa_qwen/    package: data, prompts, inference, training commands, scoring, judge, bootstrap, tables, figures
configs/             YAML for every run: zeroshot/*, train/{base,e1,e2,e3}_{4b,9b}, infer/phase2, judge, data
scripts/             one entry point per step (see the Makefile); scripts/slurm/ holds the sbatch wrappers
notebooks/           results walkthrough (reads only results/)
tests/               pytest suite (CPU only, uses data/sample/)
results/             tables, score summaries, per-question CSVs, training logs, figures, judge-validation sheet
data/sample/         120 sample questions with images, for tests and smoke runs (see [Data](#data))
```

Large outputs are not committed. Predictions, judge verdicts and per-item scores go to `work/`, and checkpoints to
`output/`.

## Hardware and software

- **GPUs:** NVIDIA H100 80GB HBM3, 4 per node, with about 755 GB of host RAM per node, on a SLURM cluster running
  Rocky Linux 9. The project used at most 4 GPUs at a time.
- **Driver and CUDA:** NVIDIA driver 610.43.02, CUDA 13.0 (torch 2.11.0 cu130 wheels). The `CUDA/13.0.0` toolkit
  module provides nvcc for source builds.
- **Python 3.12.13**, with vLLM 0.22.0, ms-swift 4.6.0, transformers 5.19.0, peft 0.20.0, deepspeed 0.19.9 and
  flash-attn 2.8.3.
- **Total compute:** about 121 GPU-hours across both phases. This includes failed attempts and two validation jobs
  that hung for 12 hours each. Every job is listed in `results/compute.csv`.

## Setup

Two Python environments are needed, because their dependencies conflict (see [Engineering issues](#engineering-issues-and-fixes)).
Both setup targets use [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AdilTK/deep_learning_fall_2026_course_project.git && cd deep_learning_fall_2026_course_project/qwen_vlm
export SBATCH_ACCOUNT=<account> SBATCH_PARTITION=<gpu partition> SBATCH_QOS=<qos>   # your cluster (SLURM reads these)

make setup-infer   # .venv-infer: vLLM, swift infer, judge, merge, scoring (tilelang removed)
make setup-train   # .venv-train: ms-swift training + tilelang; then builds flash-attn + causal-conv1d
make setup-dev     # .venv-dev: pytest + ruff only (CPU)
```

**Building the training environment's CUDA extensions.** `make setup-train` builds flash-attn 2.8.3 and
causal-conv1d from source against torch's CUDA 13.0. On a cluster it does this in a 1-GPU job (`run_b`); without
SLURM it builds locally. nvcc must match `torch.version.cuda`, so the build loads `CUDA/13.0.0` (override with
`PVQ_CUDA_MODULE`). flash-attn ignores `TORCH_CUDA_ARCH_LIST` and compiles 5 GPU architectures by default, which hit a
4-hour limit for us. Building with **`FLASH_ATTN_CUDA_ARCHS=90`** (H100 only, set by `scripts/build_cuda_extensions.sh`)
took 7 minutes on 64 CPUs.

**Paths.** All paths are relative to the repository or set by environment variables, so nothing depends on one
machine:

| Variable | Default | Holds |
|---|---|---|
| `PVQ_DATA_DIR` | `data/` | prepared data |
| `PVQ_MODELS_DIR` | `models/` | local model weights |
| `PVQ_OUTPUT_DIR` | `output/` | checkpoints |
| `PVQ_WORK_DIR` | `work/` | predictions, verdicts, per-item scores |
| `PVQ_RESULTS_DIR` | `results/` | committed results |

## Data

Datasets are never committed. `make data` runs on a node with internet access. It downloads
[`nursultandev/pathmmu-pathvqa`](https://huggingface.co/datasets/nursultandev/pathmmu-pathvqa) and builds the JSONL and
image files:

- **Phase 2:** the `pathmmu_trainable` and `pathvqa` configs at the pinned revision
  `73858c3002eae247ebad38278da4071cbaa5f808`.
- **Phase 1:** the original `pathmmu` test split and `pathvqa` test at revision `03d0329875909269b236b9c0e68a2e9fdbc0e4dd`.
  Phase 1 was downloaded unpinned on 2026-11-02, and this is the revision recorded in that download's metadata.

`make download-models` fetches Qwen3.5-4B, Qwen3.5-9B, Patho-R1-7B and Qwen3.6-27B into `models/`. GPU jobs then run
with `HF_HUB_OFFLINE=1`.

| Config | Train | Validation | Test |
|---|---:|---:|---:|
| `pathmmu_trainable` (multiple choice, 2–16 options) | 8,392 | 704 | 1,165 |
| `pathvqa` (yes/no + open-ended) | 19,654 | 6,259 | 6,719 |

`data/sample/` holds 20 questions per split with their images (2.7 MB). `make test` and `make smoke` use it without the
full download. It is an excerpt of the dataset at revision `73858c3…` and is **not** covered by this repository's MIT
license:

- **PathMMU** (CC BY-ND 4.0, non-commercial research use): images are byte-identical copies, never resized or
  re-encoded. Questions from the PathCLS source are left out, because some of its underlying datasets (e.g. MHIST)
  forbid redistribution.
- **PathVQA** (MIT per the upstream card): copyright in images and captions from *Textbook of Pathology*, *Basic
  Pathology* and the PEIR digital library stays with their publishers and authors.

Full terms are in the dataset's `SOURCE_TERMS.md`. `python scripts/make_sample.py` rebuilds the sample after `make data`.

## Results files

All files in `results/` are small and derived; raw predictions are not committed.

| File | Content | Made by |
|---|---|---|
| `tables/phase2_pathmmu.{csv,png}` | Phase 2, 8 models on PathMMU test: accuracy, per source, 95% CI | `make tables` |
| `tables/phase2_pathvqa.{csv,png}` | Phase 2, 8 models on PathVQA test: total, yes/no, judge, EM, recall, F1, 95% CI | `make tables` |
| `tables/phase1_zeroshot.{csv,png}` | Phase 1, 5 zero-shot variants on PathMMU + PathVQA, with both averages | `make tables` |
| `scores/<model>_<dataset>_test.json` | Phase 2 metric summaries (8 models × 2 test sets) | `make score` |
| `phase1/summary.json` | Phase 1 metric summary per model and question group | `make zeroshot-score` |
| `phase1/phase1_outputs.csv.gz` | Phase 1, one row per model × question (correct, judge verdict, parseable, tokens) | `make export` |
| `per_question/{pathvqa,pathmmu}_test.csv` | Phase 2, one row per question with each model's correctness and answer length | `make export` |
| `training/training_log.csv` | All 6 LoRA runs: train/eval loss, lr, grad norm, memory, speed per logged step | `make export` |
| `training/val_scores.csv` | Validation score of every checkpoint, chosen = 1 | `make export` |
| `figures/loss_curves.png`, `figures/val_scores.png` | Loss curves and validation scores per checkpoint | `make figures` |
| `judge_validation/judge_validation{,_key}.csv` | 150 random open-ended baseline answers (seed 0) to label by hand, and the judge's verdicts | `make judge-sheet` |
| `compute.csv` | Every SLURM job of both phases (stage, model size, GPUs, minutes, final state) | `sacct` |

Notes:

- `x_lo` / `x_hi` columns are the 95% bootstrap CI bounds of `x` (1,000 resamples, seed 0).
- In `per_question/*`, `<m>_correct` uses the judge for open-ended questions; `image_id` is the first 16 hex
  characters of the image hash.
- In `phase1_outputs.csv.gz`, `correct` is exact match for open-ended questions (the original Phase 1 scoring) and
  `judge_correct` is the judge's verdict.
- `train_speed_it_s` in `training_log.csv` is ms-swift's running average since the start of training.
- `compute.csv` includes failed, timed-out and out-of-memory jobs, but not jobs cancelled while pending. Job 37940
  shows COMPLETED although the judge inside it exited 1; it was rerun as 37944.

## Reproducing every number

GPU targets submit SLURM jobs when `sbatch` is available, and otherwise run on the local GPUs (`SLURM=0` forces local
runs). CPU targets always run locally.

```bash
# Phase 1: zero-shot
make zeroshot          # 5 models x 4 shards on 4 GPUs (thinking variants first)
make zeroshot-judge    # Qwen3.6-27B judge, 4 x 1 GPU
make zeroshot-score    # -> results/phase1/summary.json

# Phase 2: everything as one SLURM dependency chain (baselines, 6 runs, selection, merges, tests, judge)
make pipeline
#   ...or step by step, for EXP in E2 E1 E3 (E3 needs E2's merge) and SIZE in 4B 9B:
make baseline                       # 4B/9B on both test sets
make train    EXP=E2 SIZE=4B        # LoRA, 2 GPUs
make validate EXP=E2 SIZE=4B        # every checkpoint on validation, 1-GPU array, 2 at a time
make select   EXP=E2 SIZE=4B        # choose the checkpoint; for E2 also merges it -> output/merged/e2_qwen35-4b
make test-infer EXP=E2 SIZE=4B      # chosen checkpoint on both test sets  (make eval = all six)
make judge                          # judge all PathVQA open-ended predictions, 1 GPU

# Results (CPU)
make results           # score -> results/scores, export CSVs, tables, figures
make judge-sheet       # judge validation sheet (make judge-sheet ARGS=--agreement once it is labelled)
```

Seeds:

- **Training:** seed 42 (`swift sft --seed 42`).
- **Inference:** `swift infer --seed 42`, which is swift's default. vLLM engines use seed 0.
- **Bootstrap CIs and random samples:** seed 0, with 1,000 resamples per CI.

Decoding is greedy everywhere (temperature 0) and thinking is off in Phase 2. Every script logs its seed.

**Verification.** The committed `results/` were regenerated with this repository's code from the original run outputs:

- **Phase 1:** `results/phase1/summary.json` is identical to the original.
- **Phase 2 test scores:** all 16 score summaries and their per-item scores match the originals exactly.
- **Checkpoint selection:** the validation scores of all 56 checkpoints match bit for bit, and the same six
  checkpoints are chosen.

**Expected runtimes** (from the SLURM accounting of the actual runs, on H100s):

| Step | Resources | Wall time |
|---|---|---|
| Phase 1 zero-shot, all 5 models | 4 GPUs | 4 h 37 min |
| Phase 1 judge | 4 x 1 GPU | 3–5 min per shard |
| Baseline, one model on one test set | 1 GPU | 12–18 min |
| LoRA training, E2 (PathMMU, 789 steps) | 2 GPUs | 37 min (4B), 47 min (9B) |
| LoRA training, E1 / E3 (PathVQA, 1,845 steps) | 2 GPUs | 1 h 23 min (4B), 1 h 36 min (9B) |
| Validation of one checkpoint | 1 GPU | 5–50 min (4B), 16–75 min (9B) |
| Test inference, one model on one test set | 1 GPU | 5–11 min |
| Phase 2 judge, 6 files x 3,357 answers | 1 GPU | 9 min |

The first vLLM job on a node also spends about 30 minutes JIT-compiling FlashInfer kernels; see the issues below.

## Checkpoints

The six chosen LoRA adapters are attached to the [v1.0 release](https://github.com/AdilTK/deep_learning_fall_2026_course_project/releases)
as zip files. Each zip contains `adapter_model.safetensors`, `adapter_config.json`, ms-swift's `args.json` and
`trainer_state.json`, and the validation scores of every checkpoint (`selection.json`). E3's `adapter_config.json`
names `merged-e2-qwen35-<size>` as its base model.

| Asset | Base weights | Chosen on |
|---|---|---|
| `pathvqa-qwen35-4b-e1-lora-step1200.zip` | Qwen/Qwen3.5-4B | PathVQA val |
| `pathvqa-qwen35-9b-e1-lora-step1200.zip` | Qwen/Qwen3.5-9B | PathVQA val |
| `pathvqa-qwen35-4b-e2-lora-step600.zip` | Qwen/Qwen3.5-4B | PathMMU val |
| `pathvqa-qwen35-9b-e2-lora-step300.zip` | Qwen/Qwen3.5-9B | PathMMU val |
| `pathvqa-qwen35-4b-e3-lora-step1000.zip` | **Qwen3.5-4B + E2 adapter, merged** | PathVQA val |
| `pathvqa-qwen35-9b-e3-lora-step1200.zip` | **Qwen3.5-9B + E2 adapter, merged** | PathVQA val |

**E3 adapters do not apply to the plain base model.** E3 was trained on Qwen3.5 *with the E2 adapter merged in*. To use
one, first rebuild that merged model from the matching E2 asset:

```bash
swift export --model Qwen/Qwen3.5-4B --adapters pathvqa-qwen35-4b-e2-lora-step600 --merge_lora true \
    --attn_impl sdpa --output_dir merged-e2-qwen35-4b
IMAGE_MAX_TOKEN_NUM=1024 swift infer --model merged-e2-qwen35-4b --adapters pathvqa-qwen35-4b-e3-lora-step1000 \
    --infer_backend vllm --enable_thinking false --temperature 0 --max_new_tokens 64 --val_dataset data/pathvqa_test.jsonl
```

E1 and E2 adapters load directly on `Qwen/Qwen3.5-4B` or `Qwen/Qwen3.5-9B`. Optimizer states were not released.
Locally, `make release-assets` rebuilds the zips from `output/`.

## Engineering issues and fixes

- **vLLM attention backend.** vLLM's default backend (FlashAttention 3) was about 26 times slower on our H100s.
  Every engine therefore uses `attention_backend=FLASHINFER`.
- **FlashInfer kernel cache, one per node.** FlashInfer JIT-compiles its kernels into a cache directory. Its ninja
  dependencies include each node's `/usr/local/cuda` headers, whose timestamps differ between nodes. A cache shared in
  the home directory was therefore rebuilt (about 30 minutes for `gdn_prefill_sm90`) whenever a job landed on a
  different node, which looked like hung engines. Concurrent rebuilds also collided. A private copy per job recompiles
  everything as well. The fix is one cache per node:
  `FLASHINFER_WORKSPACE_BASE=$HOME/.cache/flashinfer_per_node/$(hostname -s)` (in `scripts/slurm/common.sh`). Each
  job also gets its own vLLM and Triton caches on `/dev/shm`, because engines sharing those caches hung at start-up.
- **Two environments.** The training kernels (flash-linear-attention's gated-delta backward on Hopper) require
  `tilelang`. But tilelang ships a stub `libcudart` that vLLM loads instead of the real CUDA runtime, which fails with
  `undefined symbol: cudaDeviceReset`. So `.venv-train` has tilelang and `.venv-infer` does not. Training also needs
  the full CUDA 13.0 toolkit for tilelang's JIT, because pip's nvcc does not match pip's CCCL headers. It also needs
  `TMPDIR` on `/dev/shm`, because `/tmp` is noexec on our compute nodes.
- **One vLLM engine per job.** Running two engines in one 2-GPU job used about 330 GB of host RAM, and one engine
  froze, twice, until the 12-hour limit (jobs in `results/compute.csv`). Validation and test now run as 1-GPU SLURM
  arrays with one engine each. Each job has a 90-minute timeout and one retry. Before the retry, every process left in
  the job's cgroup is killed, because vLLM's `EngineCore` child otherwise keeps holding the GPU memory.
- **Merging on CPU.** `swift export --merge_lora` reloads the model with the run's `flash_attention_2`, which needs a
  GPU. Merging runs on CPU, so it uses `--attn_impl sdpa`.
- **Host memory.** A selection job that finished all its work was still marked `OUT_OF_MEMORY` (host RAM, not GPU),
  which broke the SLURM dependency chain. Inference jobs request 200 GB of host RAM.
- **Judge on one GPU.** Qwen3.6-27B is a hybrid model with one Mamba cache block per running sequence, so one H100 fits
  only about 350 concurrent sequences. The judge uses `max_num_seqs=256`.

## Limitations

- **The splits are not patient-independent.** Different images can come from the same case, and PathVQA asks many
  questions per image (19,654 training questions on 2,599 images). The fine-tuned scores may be optimistic.
- **The LLM judge has not yet been checked against human labels.** The sheet for this is in
  `results/judge_validation/`. Exact match, token recall and F1 lead to the same conclusions.
- **Each setting was trained once,** with one seed and no hyperparameter search. Differences of 1–2 points between
  fine-tuned models are within the confidence intervals.
- **Our PathMMU numbers are not comparable to published PathMMU results.** Our test split is the dataset's modified
  `test_tiny`, not the original split.

## Citation

```bibtex
@misc{taibassarov2026pathvqaqwen,
  title        = {Pathology {VQA} with {Qwen3.5}: Zero-Shot Evaluation and {LoRA} Fine-Tuning on {PathMMU} and {PathVQA}},
  author       = {Taibassarov, Adil},
  year         = {2026},
  howpublished = {Deep Learning course project, Fall 2026},
  url          = {https://github.com/AdilTK/deep_learning_fall_2026_course_project}
}
```

Please also cite the datasets and models: PathVQA (He et al., 2020, arXiv:2003.10286), PathMMU (Sun et al., 2024,
arXiv:2401.16355), Qwen3.5 and Qwen3.6 (Qwen Team), Patho-R1 (arXiv:2505.11404), ms-swift and vLLM. The dataset
mirror's `CITATIONS.bib` lists the image sources.

## License

The code is MIT licensed (see `LICENSE`). The sample data and the released adapters keep the terms of their sources:
the PathMMU and PathVQA licenses and the Qwen model licenses.
