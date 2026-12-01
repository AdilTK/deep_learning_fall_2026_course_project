import pytest
import torch

from pathology_vqa.encoder import pool_regions
from pathology_vqa.fusion import B1, B2, EXPECTED_COUNTS, TokenFusionModel
from pathology_vqa.fusion_training import inventory, lr_for_step


def test_pooling_preserves_neighboring_cells() -> None:
    spatial = torch.arange(784, dtype=torch.float32).reshape(1, 784, 1).expand(1, 784, 768)
    complete = torch.cat((torch.zeros(1, 1, 768), spatial), 1)
    regions = pool_regions(complete)
    assert regions.shape == (1, 196, 768)
    assert regions[0, 0, 0] == pytest.approx((0 + 1 + 28 + 29) / 4)


@pytest.mark.parametrize("architecture", [B1, B2])
def test_head_matches_project_architecture(architecture: str) -> None:
    model = TokenFusionModel(architecture)
    assert model.parameter_counts()["total"] == EXPECTED_COUNTS[architecture]


def test_selection_inventory_is_canonical_and_train_only() -> None:
    records = [
        {"dataset": "pathvqa", "split": "train", "answer": text} for text in [" YES  ", "yes", "No"]
    ]
    assert inventory(records) == ["no", "yes"]
    records[-1]["split"] = "validation"
    with pytest.raises(ValueError):
        inventory(records)


def test_schedule_warms_up_and_decays() -> None:
    config = {"learning_rate": 0.001, "warmup_fraction": 0.05, "final_lr_fraction": 0.1}
    assert lr_for_step(1, 100, config) == pytest.approx(0.0002)
    assert lr_for_step(5, 100, config) == pytest.approx(0.001)
    assert lr_for_step(100, 100, config) == pytest.approx(0.0001)
