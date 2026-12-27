"""Unit tests for the experiment runners — fake detector/explainer, real Deletion. CI-safe.

The pipeline smoke test (tests/test_pipeline.py) stubs run_rq1/run_rq2 because CI has no data,
checkpoint or explainer models; the real metric wiring is covered here on a toy example.
"""

import json

import numpy as np
import pytest

from src.experiments.faithfulness import _summarize, run_faithfulness
from src.interventions.deletion import Deletion
from src.reporting.tables import build_summary_table

TEXT = "a b c d"  # 4 word-level tokens


class FakeDetector:
    """P(AI) depends only on the token count of the text."""

    name = "fake"

    def predict_proba(self, texts):
        table = {4: 0.9, 3: 0.5, 2: 0.3, 1: 0.1}
        return [table[len(t.split())] for t in texts]


class FakeExplainer:
    """Fixed attributions: token 0 most important, token 3 least."""

    name = "fake"

    def explain(self, text):
        tokens = text.split()
        return tokens, np.array([0.4, 0.3, 0.2, 0.1][: len(tokens)])

    def explain_draws(self, text):
        return [self.explain(text)[1]]


def _cfg(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with (data_dir / "test.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"text": TEXT, "label": 1}) + "\n")
    return {
        "seed": 42,
        "data": {"dir": str(data_dir) + "/"},
        "top_k": [1, 2],
        "explainers": ["fake"],
        "interventions": ["deletion"],
        "experiments": {"split": "test", "n_samples": 10, "output_dir": str(tmp_path / "results")},
    }


@pytest.fixture(autouse=True)
def _fake_builders(monkeypatch):
    monkeypatch.setattr(
        "src.experiments.faithfulness.build_explainers", lambda cfg, det, names=None: {"fake": FakeExplainer()}
    )
    monkeypatch.setattr(
        "src.experiments.faithfulness.build_interventions",
        lambda cfg, names=None, detector=None: {"deletion": Deletion()},
    )


def test_metric_math_on_toy_example(tmp_path):
    # p_full = 0.9 (predicted AI). top-1 = {a}, top-2 = {a, b}.
    # remove top-1 -> "b c d" (3 tok, p=0.5): comp@1 = 0.4;  remove top-2 -> "c d" (p=0.3): comp@2 = 0.6
    # keep top-1   -> "a" (p=0.1): suff@1 = 0.8;               keep top-2   -> "a b" (p=0.3): suff@2 = 0.6
    # deletion AUC over K=[1,2] with probs [0.5, 0.3] = 0.4
    summary = run_faithfulness(_cfg(tmp_path), FakeDetector(), rq="test")
    m = summary["deletion|fake"]
    assert m["comprehensiveness"] == {1: pytest.approx(0.4), 2: pytest.approx(0.6)}
    assert m["sufficiency"] == {1: pytest.approx(0.8), 2: pytest.approx(0.6)}
    assert m["deletion_auc"] == pytest.approx(0.4)


def test_outputs_written(tmp_path):
    cfg = _cfg(tmp_path)
    run_faithfulness(cfg, FakeDetector(), rq="test")
    out = tmp_path / "results" / "test"
    recs = [json.loads(line) for line in (out / "deletion_fake.jsonl").read_text().splitlines()]
    assert len(recs) == 2  # one "remove" + one "keep" record for the single text
    assert json.loads((out / "test_summary.json").read_text())["deletion|fake"]["deletion_auc"] == pytest.approx(0.4)


def test_rq_wrappers_pass_scope(monkeypatch):
    from src.experiments import rq1, rq2

    calls = []
    monkeypatch.setattr("src.experiments.rq1.run_faithfulness", lambda cfg, det, **kw: calls.append(("rq1", kw)))
    monkeypatch.setattr("src.experiments.rq2.run_faithfulness", lambda cfg, det, **kw: calls.append(("rq2", kw)))
    rq1.run_rq1({}, None)
    rq2.run_rq2({}, None)
    assert calls == [("rq1", {"intervention_names": ["deletion"], "rq": "rq1"}), ("rq2", {"rq": "rq2"})]


def test_resume_skips_done_texts(tmp_path):
    """A restarted run must skip finished texts and must not duplicate their records."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with (data_dir / "test.jsonl").open("w", encoding="utf-8") as f:
        f.write(json.dumps({"text": "a b c d", "label": 1}) + "\n")
        f.write(json.dumps({"text": "a b c", "label": 1}) + "\n")
    cfg = {
        "seed": 42,
        "data": {"dir": str(data_dir) + "/"},
        "top_k": [1, 2],
        "explainers": ["fake"],
        "interventions": ["deletion"],
        "experiments": {"split": "test", "n_samples": 1, "output_dir": str(tmp_path / "results")},
    }
    run_faithfulness(cfg, FakeDetector(), rq="test")
    out = tmp_path / "results" / "test"
    assert json.loads((out / "test_progress.json").read_text())["done"] == [0]

    cfg["experiments"]["n_samples"] = 2  # "restart" with more texts to cover: only id 1 is new
    summary = run_faithfulness(cfg, FakeDetector(), rq="test")
    assert json.loads((out / "test_progress.json").read_text())["done"] == [0, 1]
    recs = [json.loads(line) for line in (out / "deletion_fake.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in recs) == [0, 0, 1, 1]  # remove + keep per text, no duplicates
    assert set(summary) == {"deletion|fake"}

    run_faithfulness(cfg, FakeDetector(), rq="test")  # everything done -> nothing appended
    recs2 = [json.loads(line) for line in (out / "deletion_fake.jsonl").read_text().splitlines()]
    assert len(recs2) == len(recs)


def test_summary_covers_every_explainer_file(tmp_path, monkeypatch):
    """Regression: resume dedupe is per output file — (id, kind) legitimately repeats across explainer files."""
    monkeypatch.setattr(
        "src.experiments.faithfulness.build_explainers",
        lambda cfg, det, names=None: {"fake_a": FakeExplainer(), "fake_b": FakeExplainer()},
    )
    summary = run_faithfulness(_cfg(tmp_path), FakeDetector(), rq="test")
    assert set(summary) == {"deletion|fake_a", "deletion|fake_b"}
    for key in summary:
        assert summary[key]["comprehensiveness"] == {1: pytest.approx(0.4), 2: pytest.approx(0.6)}


def test_run_refuses_to_resume_on_another_setup(tmp_path):
    cfg = _cfg(tmp_path)
    run_faithfulness(cfg, FakeDetector(), rq="test")
    cfg["top_k"] = [1, 2, 3]
    with pytest.raises(RuntimeError, match="another setup"):
        run_faithfulness(cfg, FakeDetector(), rq="test")


def test_run_refuses_to_resume_on_another_detector_window(tmp_path):
    cfg = _cfg(tmp_path)
    run_faithfulness(cfg, FakeDetector(), rq="test")

    class WideDetector(FakeDetector):
        max_length = 256

    with pytest.raises(RuntimeError, match="another setup"):
        run_faithfulness(cfg, WideDetector(), rq="test")


def test_run_refuses_records_without_a_setup_record(tmp_path):
    """Records from before the setup guard existed must be moved aside, not resumed on top of."""
    cfg = _cfg(tmp_path)
    out = tmp_path / "results" / "test"
    out.mkdir(parents=True)
    (out / "deletion_fake.jsonl").write_text(json.dumps({"id": 0, "kind": "remove"}) + "\n")
    with pytest.raises(RuntimeError, match="without a setup record"):
        run_faithfulness(cfg, FakeDetector(), rq="test")


def test_short_long_stratification(tmp_path, monkeypatch):
    """Records carry the window flag; the summary and the table break the metrics down by stratum."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    with (data_dir / "test.jsonl").open("w") as f:
        f.write(json.dumps({"text": "a b c d", "label": 1}) + "\n")  # short: fits the 4-word window
        f.write(json.dumps({"text": "a b c d e f g h", "label": 1}) + "\n")  # long: 4 invisible words
    cfg = {
        "seed": 42,
        "data": {"dir": str(data_dir) + "/"},
        "top_k": [1, 2],
        "explainers": ["fake"],
        "interventions": ["deletion"],
        "experiments": {"split": "test", "n_samples": 2, "output_dir": str(tmp_path / "results")},
    }

    class WindowDetector:
        name = "window-fake"
        max_length = 4

        def visible_words(self, text):
            n = len(text.split())
            return [True] * min(4, n) + [False] * max(0, n - 4)

        def predict_proba(self, texts):
            return [0.9 if "a" in t.split() else 0.1 for t in texts]

    class DescendingExplainer:
        name = "fake"

        def explain(self, text):
            tokens = text.split()
            return tokens, np.arange(len(tokens), 0, -1, dtype=float)

        def explain_draws(self, text):
            return [self.explain(text)[1]]

    monkeypatch.setattr(
        "src.experiments.faithfulness.build_explainers", lambda cfg, det, names=None: {"fake": DescendingExplainer()}
    )
    summary = run_faithfulness(cfg, WindowDetector(), rq="test")
    m = summary["deletion|fake"]
    assert set(m["strata"]) == {"short", "long"}
    # both texts lose "a" (the top-1 word) on removal: p 0.9 -> 0.1, comprehensiveness@1 = 0.8
    assert m["strata"]["short"]["comprehensiveness"][1] == pytest.approx(0.8)
    assert m["strata"]["long"]["comprehensiveness"][1] == pytest.approx(0.8)
    assert m["comprehensiveness"][1] == pytest.approx(0.8)  # the overall number is the mean over both

    table = build_summary_table(summary, [1, 2])
    assert set(table["stratum"]) == {"all", "short", "long"} and len(table) == 3


def test_variants_are_built_inside_the_window(tmp_path, monkeypatch):
    """No previously invisible tail word may enter the detector's input on any variant (decision 2026-12-26)."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    text = "a b c d e f g h"  # 8 words; the detector's window covers only the first 4
    with (data_dir / "test.jsonl").open("w") as f:
        f.write(json.dumps({"text": text, "label": 1}) + "\n")
    cfg = {
        "seed": 42,
        "data": {"dir": str(data_dir) + "/"},
        "top_k": [1, 2],
        "explainers": ["fake"],
        "interventions": ["deletion"],
        "experiments": {"split": "test", "n_samples": 1, "output_dir": str(tmp_path / "results")},
    }

    class WindowDetector:
        name = "window-fake"
        max_length = 4

        def __init__(self):
            self.scored = []

        def visible_words(self, text):
            n = len(text.split())
            return [True] * min(4, n) + [False] * max(0, n - 4)

        def predict_proba(self, texts):
            self.scored += texts
            return [0.9 if "a" in t.split() else 0.1 for t in texts]

    class DescendingExplainer:
        name = "fake"

        def explain(self, text):
            tokens = text.split()
            return tokens, np.arange(len(tokens), 0, -1, dtype=float)

        def explain_draws(self, text):
            return [self.explain(text)[1]]

    monkeypatch.setattr(
        "src.experiments.faithfulness.build_explainers", lambda cfg, det, names=None: {"fake": DescendingExplainer()}
    )
    det = WindowDetector()
    run_faithfulness(cfg, det, rq="test")

    variants = [t for t in det.scored if t != text]  # the first call scores the full text itself
    assert variants
    for t in variants:  # no tail word (e f g h) ever enters the detector's input
        assert not {"e", "f", "g", "h"} & set(t.split()), t
    assert "b c d" in variants  # remove top-1 ("a") from the head "a b c d"
    assert "c d" in variants  # remove top-2
    assert "a" in variants and "a b" in variants  # keep top-1 / top-2


def test_summarize_tolerates_a_torn_line(tmp_path, capsys):
    """A hard kill mid-write leaves a torn JSONL line; summarizing must skip it, not crash."""
    cfg = _cfg(tmp_path)
    run_faithfulness(cfg, FakeDetector(), rq="test")
    out = tmp_path / "results" / "test"
    with (out / "deletion_fake.jsonl").open("a") as f:
        f.write('{"id": 0, "kind": "rem')  # torn line, as a hard kill mid-write would leave
    summary = _summarize(out)
    assert set(summary) == {"deletion|fake"}
    assert "skipping unparseable line" in capsys.readouterr().out
