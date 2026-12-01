import json
from pathlib import Path

import torch
from torch import nn

from pathology_vqa.encoder import FeatureStore
from pathology_vqa.text_tuning import SUFFIX, fit


class SmallEncoder:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.model = nn.Module()
        self.model.text = nn.Module()
        self.model.text.transformer = nn.Module()
        self.model.text.transformer.resblocks = nn.ModuleList([nn.Linear(2, 2) for _ in range(12)])

    def text_values(self, texts: list[str], keep_tokens: bool, chunk_batch: int) -> list:
        result = []
        for text in texts:
            x = torch.tensor([float(len(text)) / 40, 1.0])
            for block in self.model.text.transformer.resblocks:
                x = x + 0.2 * block(x).tanh()
            result.append((x, x[None]))
        return result


class SmallHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scorer = nn.Linear(2, 1)

    def forward_batch(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.scorer(batch["joint_features"]).squeeze(-1)


def test_epoch_zero_tie_and_exact_trainable_text_blocks(tmp_path: Path) -> None:
    torch.manual_seed(9)
    encoder, head = SmallEncoder(), SmallHead()
    before = {name: p.detach().clone() for name, p in encoder.model.named_parameters()}
    row = {
        "question": "Identify the tissue",
        "option_bodies": ["A", "long option"],
        "answer_index": 1,
        "image_sha256": "a",
    }
    validation = [{**row, "option_bodies": ["A", "A"], "answer_index": 0}]
    store = FeatureStore(tmp_path / "cache")
    store.put_many("image", ["a"], [(torch.ones(512), torch.zeros(196, 768))])
    config = {
        "seed": 0,
        "epochs": 10,
        "microbatch": 1,
        "effective_batch": 64,
        "head_learning_rate": 3e-5,
        "encoder_learning_rate": 1e-5,
        "matrix_weight_decay": 0.01,
        "gradient_clip_norm": 1.0,
        "warmup_fraction": 0.05,
        "final_lr_fraction": 0.1,
    }
    try:
        fit(head, encoder, store, [row], validation, config, tmp_path / "run", "fixture", 7)
    finally:
        store.close()
    selected = torch.load(tmp_path / "run/best.pt", weights_only=True)
    logs = [
        json.loads(line) for line in (tmp_path / "run/train_log.jsonl").read_text().splitlines()
    ]
    assert selected["epoch"] == 0
    assert [(r["epoch"], r["optimizer_steps"]) for r in logs] == [(i, i) for i in range(11)]
    for name, p in encoder.model.named_parameters():
        assert p.requires_grad == name.startswith(SUFFIX)
        assert torch.equal(p, before[name]) != p.requires_grad
    assert not encoder.model.training
