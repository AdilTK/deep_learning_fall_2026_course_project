# Adapting Vision–Language Models for Pathology Question Answering

Can a model trained on a laptop answer questions about pathology images as accurately as a larger vision–language model? We trained a compact fusion head on CONCH image and text features and compared it with Qwen3.5-4B and Qwen3.5-9B adapted with LoRA. The CONCH ensemble reached 63.76% overall exact match on PathVQA, close to the two tuned Qwen models (64.3% and 65.5%). On the PathMMU project test, tuned Qwen reached 84.3–84.9%, compared with 54.94% for text-tuned CONCH.

| Implementation | Training hardware | Setup, training and evaluation |
| --- | --- | --- |
| CONCH fusion | MacBook Pro with Apple M5 Pro and 48 GB unified memory | [CONCH guide](conch_fusion/README.md) |
| Qwen3.5 zero-shot evaluation and LoRA fine-tuning | Two NVIDIA H100 GPUs for LoRA training | [Qwen guide](qwen_vlm/README.md) |

## Experiments

**CONCH fusion.** Each dataset has a four-block head with about 21 million trainable parameters. Question tokens attend to 196 image regions extracted by the frozen CONCH vision encoder. On [PathVQA](https://pathvqachallenge.grand-challenge.org/Data_Info/), it predicts one of 3,225 answers seen in training. On [PathMMU](https://huggingface.co/datasets/jamessyx/PathMMU), it scores each answer option. We compared token fusion with text-only and pooled-feature baselines. The highest-scoring CONCH variants were a token-fusion and five-view ensemble on PathVQA and a model with the final two CONCH text blocks fine-tuned on PathMMU. [Public fusion checkpoints](https://huggingface.co/nursultandev/pathology-vqa-conch-fusion)

![Four CONCH fusion blocks use question tokens to attend to image regions, followed by a PathVQA answer classifier or a PathMMU option scorer.](conch_fusion/figures/architecture.png)

**Qwen3.5.** We evaluated both model sizes with and without thinking and compared them with Patho-R1-7B in a separate zero-shot benchmark. We then trained each Qwen size under three settings. E1 used PathVQA, E2 used PathMMU, and E3 continued from E2 on PathVQA. Each LoRA run used rank 16, a frozen vision encoder, three epochs and an effective batch of 32. We selected checkpoints on validation and evaluated each on both project test sets. [Zero-shot results](qwen_vlm/results/tables/phase1_zeroshot.csv) · [Training loss curves](qwen_vlm/results/figures/loss_curves.png)

![Validation scores for choosing checkpoints in the six Qwen3.5 fine-tuning runs.](qwen_vlm/results/figures/val_scores.png)

## PathVQA results

The test contains 3,362 yes/no and 3,357 open-ended questions. The table reports answer matching. For the separate evaluation using a Qwen3.6-27B judge on open answers, Qwen E1 scored 68.2% (4B) and 70.1% (9B) overall. [CONCH results](conch_fusion/results/metrics.csv) · [Qwen results by setting and metric](qwen_vlm/results/tables/phase2_pathvqa.csv)

| Model and training setting | Overall exact match (%) | Yes/no accuracy (%) | Open exact match (%) | Training time (min) |
| --- | ---: | ---: | ---: | ---: |
| CONCH four-block fusion | 63.45 | 89.5 | 37.3 | 47.91 |
| CONCH token fusion + five-view ensemble | 63.76 | 89.7 | **37.7** | 50.92 |
| Qwen3.5-4B, E1 | 64.3 | 94.2 | 34.4 | 83 |
| Qwen3.5-9B, E1 | **65.5** | **94.7** | 36.3 | 96 |

## PathMMU results

The supervised comparison uses the project’s 1,165-question multiple-choice test across five sources, drawn from the original PathMMU `test_tiny` split. PathCLS accounts for 177 of those questions. The separate zero-shot benchmark used 8,437 questions with images from the original release. [CONCH results by source](conch_fusion/results/fusion_subgroups.csv) · [Qwen results by setting and source](qwen_vlm/results/tables/phase2_pathmmu.csv)

| Model and training setting | Overall option accuracy (%) | PathCLS accuracy (%) | Training time (min) |
| --- | ---: | ---: | ---: |
| CONCH four-block fusion | 54.42 | 92.1 | 9.63 |
| CONCH fusion + final two text blocks tuned | 54.94 | **92.7** | 77.91 |
| Qwen3.5-4B, E2 | 84.3 | 84.2 | 37 |
| Qwen3.5-9B, E2 | **84.9** | 86.4 | 47 |

CONCH times cover training on cached features. The ensemble total includes both components, and the text-tuning total includes the four-block parent. The two base heads shared 13.63 minutes of feature extraction, recorded separately from training and validation. [CONCH timing records](conch_fusion/results/training_times.csv) · [Qwen compute records](qwen_vlm/results/compute.csv)

## What the comparison shows

The laptop-trained CONCH ensemble finished within two percentage points of Qwen3.5-9B on PathVQA overall exact match and scored highest on open-ended exact match. On PathMMU, Qwen3.5-9B led by about 30 points overall. CONCH performed best on PathCLS, the subset that asks classification questions.

In the zero-shot benchmark, Qwen3.5-9B with thinking turned off had the highest overall score. Fine-tuning Qwen on either dataset improved performance mainly on that dataset. Training on PathMMU before PathVQA (E3) gave nearly the same PathVQA scores as training on PathVQA alone (E1).

## Authors

**Nursultan Amanzhol** developed and evaluated the CONCH fusion models and encoder adaptations. **Adil Taibassarov** ran and evaluated the zero-shot VLM and Qwen LoRA experiments.
