"""Pathology VQA with Qwen3.5: zero-shot evaluation and LoRA fine-tuning on PathMMU and PathVQA.

Modules:
    paths             project directories (overridable with PVQ_* environment variables)
    config            YAML run configs
    seeding           seed setting + logging
    prompts           prompt templates (Phase 1 zero-shot and Phase 2 fine-tuning)
    data              dataset download, image export, JSONL building, the small sample
    scoring           Phase 2 scoring: normalisation, option letters A-P, yes/no, EM, token recall/F1
    zeroshot_scoring  Phase 1 scoring rules (kept separate so the Phase 1 numbers reproduce exactly)
    bootstrap         95% bootstrap confidence intervals
    judge             LLM-judge prompt, reply parsing and the vLLM runner
    inference         Phase 1 vLLM runner and the Phase 2 ``swift infer`` command
    training          the ``swift sft`` / ``swift export`` commands built from configs
    selection         checkpoint selection on validation scores
    tables, figures   result tables (CSV/Markdown/PNG) and plots
"""

__version__ = "1.0.0"
