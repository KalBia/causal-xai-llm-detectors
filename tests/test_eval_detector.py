"""Unit tests for evaluate_detector with a fake detector — no checkpoint, no GPU, no M4 (CI-safe).

The real pipeline smoke test (tests/test_pipeline.py) stubs evaluate_detector because CI has no data/;
the real logic is covered here with a tiny synthetic split.
"""

import json

import pytest

from src.detectors import evaluate_detector


class FakeDetector:
    def __init__(self, probs):
        self._probs = probs

    def predict_proba(self, texts):
        return self._probs[: len(texts)]


def _write_split(tmp_path, rows, split="test"):
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    with open(d / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _cfg(tmp_path):
    return {"data": {"dir": str(tmp_path / "data") + "/"}, "detector": {"name": "fake", "checkpoint_dir": "unused"}}


def test_perfect_separation(tmp_path, monkeypatch):
    _write_split(tmp_path, [{"text": "a", "label": 0}, {"text": "b", "label": 1}])
    monkeypatch.setattr("src.detectors.build_detector", lambda cfg, name=None: FakeDetector([0.1, 0.9]))
    m = evaluate_detector(_cfg(tmp_path), "test")
    assert m["split"] == "test"
    assert m["n"] == 2
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["auroc"] == pytest.approx(1.0)


def test_mixed_predictions(tmp_path, monkeypatch):
    _write_split(tmp_path, [{"text": t, "label": y} for t, y in [("a", 0), ("b", 0), ("c", 1), ("d", 1)]])
    monkeypatch.setattr("src.detectors.build_detector", lambda cfg, name=None: FakeDetector([0.1, 0.6, 0.4, 0.8]))
    m = evaluate_detector(_cfg(tmp_path), "test")
    assert m["macro_f1"] == pytest.approx(0.5)  # pred = [0, 1, 0, 1]
    assert m["auroc"] == pytest.approx(0.75)


def test_single_class_subset_reports_auroc_none(tmp_path, monkeypatch):
    """AUROC is undefined for a single-class subset (e.g. a tiny FDGP pilot head) — must not crash."""
    _write_split(tmp_path, [{"text": "a", "label": 1}, {"text": "b", "label": 1}])
    monkeypatch.setattr("src.detectors.build_detector", lambda cfg, name=None: FakeDetector([0.9, 0.8]))
    m = evaluate_detector(_cfg(tmp_path), "test")
    assert m["auroc"] is None
    assert m["macro_f1"] == pytest.approx(1.0)
