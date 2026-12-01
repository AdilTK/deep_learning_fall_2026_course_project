"""Checks for the input transformations used on both benchmarks."""

import unittest

from pathology_vqa.datasets import (
    SHARED_IMAGE,
    is_excluded,
    normalize_answer,
    normalize_record,
    option_body,
)


class DatasetTests(unittest.TestCase):
    def test_answer_normalization(self) -> None:
        self.assertEqual(normalize_answer("  ＹＥＳ\n  "), "yes")
        self.assertEqual(normalize_answer("FOAMY\t  histiocytes"), "foamy histiocytes")

    def test_choice_order_and_labels(self) -> None:
        self.assertEqual(option_body("A) Foamy  histiocytes", 0), "Foamy histiocytes")
        self.assertEqual(option_body("A cell", 0), "A cell")
        self.assertEqual(option_body("A. Something", 2), "A. Something")
        self.assertEqual(option_body("C) Both A and B", 2), "Both A and B")

    def test_validation_exclusion_uses_dataset_split_and_hash(self) -> None:
        record = {"dataset": "pathvqa", "split": "validation", "image_sha256": SHARED_IMAGE}
        self.assertTrue(is_excluded(record))
        self.assertFalse(is_excluded({**record, "split": "train"}))
        self.assertFalse(is_excluded({**record, "dataset": "pathmmu"}))
        self.assertFalse(is_excluded({**record, "image_sha256": "a" * 64}))

    def test_multiple_choice_alignment_and_image_path(self) -> None:
        row = {
            "id": "example",
            "dataset": "pathmmu",
            "split": "test",
            "image_available": True,
            "image_sha256": "f" * 64,
            "image": {"path": "original/figure.png"},
            "question": "What is shown?",
            "source": "Atlas",
            "question_type": "multiple_choice",
            "options": ["A. Tissue", "B. Bone"],
            "answer": "B. Bone",
            "answer_index": 1,
            "answer_letter": "B",
            "answer_text": "Bone",
        }
        record = normalize_record(row, "pathmmu", "test")
        self.assertEqual(record["image"], f"images/{'f' * 64}.png")
        self.assertEqual(record["option_bodies"], ["Tissue", "Bone"])
        self.assertEqual(record["canonical_answer"], "bone")
        self.assertEqual(record["answer_index"], 1)
        with self.assertRaises(ValueError):
            normalize_record({**row, "answer_letter": "A"}, "pathmmu", "test")
        with self.assertRaises(ValueError):
            normalize_record(row, "pathmmu", "validation")
