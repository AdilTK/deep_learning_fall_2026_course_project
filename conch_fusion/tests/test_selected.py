"""Regression tests for the published fusion ensemble and the selected text blocks."""

import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from pathology_vqa.selected import (
    FiveViewClassifier,
    calibrated_ensemble,
    five_views,
    load_text_blocks,
    read_original,
    released_checkpoint,
)


class SelectedModelsTests(unittest.TestCase):
    def test_published_filename_and_legacy_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = {"run": "original-run", "filename": "pathmmu_text_tuned_fusion.pt"}
            named = root / record["filename"]
            legacy = root / record["run"] / "best.pt"
            self.assertEqual(released_checkpoint(root, record), named)
            legacy.parent.mkdir()
            legacy.touch()
            self.assertEqual(released_checkpoint(root, record), legacy)
            named.touch()
            self.assertEqual(released_checkpoint(root, record), named)
            self.assertEqual(released_checkpoint(root, {"run": record["run"]}), legacy)

    def test_validation_calibrated_probabilities_choose_the_ensemble_answer(self) -> None:
        first = np.array([[4, 0]], dtype=np.float32)
        second = np.array([[0, 8]], dtype=np.float32)
        components = [{"temperature": 1.5, "weight": 0.6}, {"temperature": 1.5, "weight": 0.4}]
        result = calibrated_ensemble(first, second, components)
        self.assertEqual(result.argmax(axis=1).item(), 0)
        np.testing.assert_allclose(result.sum(axis=1), 1.0)
        with self.assertRaises(ValueError):
            calibrated_ensemble(first, second[:, :1], components)

    def test_five_view_crop_order_and_padding(self) -> None:
        image = Image.new("RGB", (10, 5))
        image.putpixel((0, 0), (1, 2, 3))
        image.putpixel((9, 4), (4, 5, 6))
        with io.BytesIO() as buffer:
            image.save(buffer, format="PNG")
            full, tl, tr, bl, br = five_views(buffer.getvalue())
        self.assertEqual(full.size, (10, 10))
        self.assertEqual(full.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(full.getpixel((0, 2)), (1, 2, 3))
        self.assertEqual(tl.getpixel((0, 1)), (1, 2, 3))
        self.assertEqual(br.getpixel((5, 3)), (4, 5, 6))
        self.assertEqual(tr.size, bl.size)

    def test_five_view_head_matches_published_dimensions(self) -> None:
        head = FiveViewClassifier().eval()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 910233)
        with torch.no_grad():
            self.assertEqual(head(torch.zeros(2, 5, 512), torch.zeros(2, 512)).shape, (2, 3225))

    def test_selected_text_suffix_requires_both_blocks(self) -> None:
        tower = nn.Module()
        tower.transformer = nn.Module()
        tower.transformer.resblocks = nn.ModuleList(nn.Linear(2, 2) for _ in range(12))
        previous = tower.transformer.resblocks[9].weight.detach().clone()
        delta = {
            f"text.{key}": torch.zeros_like(value)
            for key, value in tower.named_parameters()
            if key.startswith(("transformer.resblocks.10.", "transformer.resblocks.11."))
        }
        load_text_blocks(tower, delta)
        torch.testing.assert_close(tower.transformer.resblocks[9].weight, previous)
        self.assertEqual(tower.transformer.resblocks[10].weight.count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            load_text_blocks(tower, dict(list(delta.items())[:-1]))

    def test_unrecognized_original_checkpoint_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            path.write_bytes(b"unused")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_original(path, "0" * 64)
