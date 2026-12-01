import json
from contextlib import closing
from pathlib import Path

import pytest
import torch

from pathology_vqa.baselines import CandidateRanker, main
from pathology_vqa.encoder import FeatureStore


@pytest.mark.parametrize("kind,count", [("text", 591873), ("global", 855809)])
def test_head_matches_original_size_and_candidate_mask(kind: str, count: int) -> None:
    model = CandidateRanker(kind).eval()
    assert sum(p.numel() for p in model.parameters()) == count
    vectors = torch.randn(2, 512)
    candidates = torch.randn(2, 3, 512)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    scores = model(vectors, vectors, candidates, mask)
    chunked = model(vectors, vectors, candidates, mask, chunk=1)
    assert scores[0, 2] == -torch.inf
    torch.testing.assert_close(scores, chunked)
    if kind == "text":
        torch.testing.assert_close(scores, model(vectors, None, candidates, mask))


@pytest.mark.parametrize("dataset,kind", [("pathvqa", "text"), ("pathmmu", "global")])
def test_training_and_scoring_from_cached_features(tmp_path: Path, dataset: str, kind: str) -> None:
    data = tmp_path / "data"
    cache = tmp_path / "cache"
    run = tmp_path / "run"
    (data / dataset).mkdir(parents=True)
    with closing(FeatureStore(cache)) as store:
        for i, text in enumerate(["Question?", "yes", "no"]):
            store.put_many("option", [text], [(torch.roll(torch.eye(1, 512).flatten(), i), None)])
        store.put_many("image_global", ["img"], [(torch.ones(512), None)])
    for split in ["train", "validation", "test"]:
        labels = ["yes", "uncovered"] if dataset == "pathvqa" and split == "test" else ["yes", "no"]
        records = []
        for i, answer in enumerate(labels):
            r = {
                "dataset": dataset,
                "split": split,
                "id": split + str(i),
                "question": "Question?",
                "image": "img.png",
                "image_sha256": "img",
                "answer": answer,
            }
            if dataset == "pathmmu":
                r.update(option_bodies=["yes", "no"], answer_index=i)
            records.append(json.dumps(r))
        (data / dataset / (split + ".jsonl")).write_text("\n".join(records) + "\n")
    cfg = {
        "seed": 0,
        "epochs": 1,
        "patience": 1,
        "microbatch": 1,
        "effective_batch": 2,
        "candidate_chunk": 2,
        "gradient_clip_norm": 1.0,
        "learning_rate": 0.0003,
        "matrix_weight_decay": 0.01,
        "dropout": 0.2,
        "hidden_dim": 8,
    }
    config = tmp_path / "settings.json"
    config.write_text(json.dumps(cfg))
    opts = [
        "--model",
        kind,
        "--dataset",
        dataset,
        "--data-dir",
        str(data),
        "--cache-dir",
        str(cache),
        "--run-dir",
        str(run),
        "--config",
        str(config),
        "--device",
        "cpu",
    ]
    main(["train", *opts])
    main(["evaluate", *opts])
    metrics = json.loads((run / "test/metrics.json").read_text())
    predictions = [
        json.loads(line) for line in (run / "test/predictions.jsonl").read_text().splitlines()
    ]
    assert metrics["total"] == len(predictions) == 2
    if dataset == "pathvqa":
        assert predictions[1]["target_index"] == -1 and predictions[1]["correct"] is False
