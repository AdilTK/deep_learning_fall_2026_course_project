"""Package the six chosen LoRA adapters as zip files for a GitHub release (no optimizer state).

Each zip ``pathvqa-qwen35-<size>-<exp>-lora-step<N>.zip`` holds:
- ``adapter_model.safetensors`` and ``adapter_config.json``. ``base_model_name_or_path`` is set to the HF base model,
  or for E3 to ``merged-e2-qwen35-<size>`` (the base model with the E2 adapter merged; see the main README).
- ``additional_config.json``, plus ms-swift's ``args.json`` and ``trainer_state.json`` with local paths stripped.
- ``selection.json`` with the validation scores of every checkpoint of the run.

Usage: python scripts/package_adapters.py [--out DIR] [--strip PREFIX ...]
       (default out: $PVQ_RELEASE_DIR or $PVQ_ROOT/release)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path

from pathvqa_qwen import config, layout, paths, training
from pathvqa_qwen.seeding import EVAL_SEED, set_seed


def asset_name(exp: str, size: str, step: int) -> str:
    return f"pathvqa-qwen35-{size.lower()}-{exp.lower()}-lora-step{step}.zip"


def sanitize(text: str, prefixes: list[str]) -> str:
    """Remove local path prefixes (longest first) so no home directory or project path is shipped."""
    for p in sorted(prefixes, key=len, reverse=True):
        text = text.replace(p, "")
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("PVQ_RELEASE_DIR", paths.ROOT / "release")))
    ap.add_argument("--strip", nargs="*", default=[], help="extra path prefixes to remove from json files")
    args = ap.parse_args()
    set_seed(EVAL_SEED, "package_adapters")
    prefixes = [f"{paths.OUTPUT}/", f"{paths.MODELS}/", f"{paths.ROOT}/", f"{Path.home()}/", *args.strip]
    args.out.mkdir(parents=True, exist_ok=True)
    for exp in layout.EXPS:
        for size in layout.SIZES:
            cfg = config.train_config(exp, size)
            run = Path(training.latest_run(cfg))
            with open(run / "chosen.json") as f:
                chosen = json.load(f)
            ck = Path(chosen["chosen"])
            if not ck.is_absolute():
                ck = run / ck.name
            step = int(ck.name.rsplit("-", 1)[1])
            assert step == cfg["chosen_step"], (exp, size, step, cfg["chosen_step"])
            base = f"Qwen/Qwen3.5-{size}" if exp != "E3" else f"merged-e2-qwen35-{size.lower()}"
            out = args.out / asset_name(exp, size, step)
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                folder = out.stem + "/"
                z.write(ck / "adapter_model.safetensors", folder + "adapter_model.safetensors")
                with open(ck / "adapter_config.json") as f:
                    acfg = json.load(f)
                acfg["base_model_name_or_path"] = base
                z.writestr(folder + "adapter_config.json", json.dumps(acfg, indent=2))
                for name in ("additional_config.json", "trainer_state.json"):
                    z.writestr(folder + name, sanitize((ck / name).read_text(), prefixes))
                sargs = json.loads(sanitize((ck / "args.json").read_text(), prefixes))
                sargs["model"] = base  # swift export/infer read the base model from here
                z.writestr(folder + "args.json", json.dumps(sargs, indent=2, ensure_ascii=False))
                rows = [{**r, "checkpoint": Path(r["checkpoint"]).name} for r in chosen["all"]]
                sel = {"chosen": ck.name, "metric": chosen["metric"], "score": chosen["score"], "all": rows}
                z.writestr(folder + "selection.json", json.dumps(sel, indent=1))
            sha = hashlib.sha256(out.read_bytes()).hexdigest()
            print(f"{out.name}\t{out.stat().st_size / 2**20:.1f} MiB\tsha256 {sha}")


if __name__ == "__main__":
    main()
