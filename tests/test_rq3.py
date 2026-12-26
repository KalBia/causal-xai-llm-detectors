"""Cross test, RQ1 reuse and paired differences (RQ3) with fake detector / explainer. CI-safe."""

import json

import numpy as np
import pandas as pd
import pytest

from src.experiments.faithfulness import run_cross_test, run_faithfulness
from src.experiments.reuse import reuse_rq1
from src.experiments.rq3 import rq3_meta
from src.interventions.deletion import Deletion
from src.reporting import run_report
from src.reporting.curves import _line_style
from src.reporting.paired import bootstrap_ci


class FakeDetector:
    """P(AI) is high if the word "a" is present, else it grows with the number of words."""

    name = "fake"

    def predict_proba(self, texts):
        return [0.9 if "a" in t.split() else 0.1 * len(t.split()) for t in texts]


class FakeExplainer:
    name = "fake"

    def __init__(self, weights):
        self.weights = weights

    def explain(self, text):
        return text.split(), np.array(self.weights)

    def explain_draws(self, text):
        return [self.explain(text)[1]]


GOOD, BAD = [4, 3, 2, 1], [1, 2, 3, 4]  # ranks "a" first / last


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test.jsonl").write_text(json.dumps({"text": "a b c d", "label": 1}) + "\n")
    monkeypatch.setattr(
        "src.experiments.faithfulness.build_interventions",
        lambda cfg, names=None, detector=None: {"deletion": Deletion()},
    )
    return {
        "data": {"dir": str(tmp_path / "data") + "/"},
        "top_k": [1, 2],
        "explainers": ["fake"],
        "experiments": {"split": "test", "n_samples": 10, "output_dir": str(tmp_path / "results")},
    }


def _run(cfg, monkeypatch, weights, **kwargs):
    monkeypatch.setattr(
        "src.experiments.faithfulness.build_explainers",
        lambda cfg, det, names=None: {"fake": FakeExplainer(weights)},
    )
    return run_faithfulness(cfg, FakeDetector(), **kwargs)


def test_cross_test_and_paired_differences(cfg, tmp_path, monkeypatch):
    _run(cfg, monkeypatch, GOOD, rq="rq3", label="original")
    _run(cfg, monkeypatch, BAD, rq="rq3", label="washed")
    summary = run_cross_test(cfg, FakeDetector(), ["fake"], ["washed"])
    # same scoring model, so the cross test reproduces what the washed ranking scores on an identical model
    assert summary["deletion|fake-washed_on_original"] == summary["deletion|fake-washed"]
    run_cross_test(cfg, FakeDetector(), ["fake"], ["washed"])  # resume: nothing appended
    out = tmp_path / "results" / "rq3"
    assert len((out / "deletion_fake-washed_on_original.jsonl").read_text().splitlines()) == 2

    tables = run_report(cfg)
    diff = tables["rq3_diff"]
    row = diff[(diff["model"] == "washed_on_original") & (diff["metric"] == "comprehensiveness") & (diff["k"] == 1)]
    # removing "a" drops P from 0.9 to 0.3 (0.6); removing "d" keeps 0.9 (0.0)
    assert row.iloc[0]["diff"] == pytest.approx(-0.6)
    assert row.iloc[0]["ci_low"] == row.iloc[0]["ci_high"] == pytest.approx(-0.6)
    assert len(pd.read_csv(out / "rq3_diff_table.csv")) == len(diff)
    assert (out / "rq3_diff_curves.png").exists()


def test_reuse_rq1(cfg, tmp_path, monkeypatch):
    assert reuse_rq1(cfg, FakeDetector(), ["fake"]) == 0  # no RQ1 records yet
    _run(cfg, monkeypatch, GOOD, rq="rq1")

    class OtherDetector(FakeDetector):
        def predict_proba(self, texts):
            return [0.7 for _ in texts]

    assert reuse_rq1(cfg, OtherDetector(), ["fake"]) == 0  # another model: refuse
    assert reuse_rq1(cfg, FakeDetector(), ["fake"]) == 1
    out = tmp_path / "results" / "rq3"
    copied = (out / "deletion_fake-original.jsonl").read_text()
    _run(cfg, monkeypatch, BAD, rq="rq3", label="original")  # already done: nothing is recomputed
    assert (out / "deletion_fake-original.jsonl").read_text() == copied


def test_bootstrap_ci_brackets_the_mean_and_grows_with_spread():
    tight = bootstrap_ci(np.full(40, 0.5))
    wide = bootstrap_ci(np.linspace(-1.0, 2.0, 40))
    assert tight == (pytest.approx(0.5), pytest.approx(0.5))  # no spread -> no uncertainty
    assert wide[0] < 0.5 < wide[1]
    assert (wide[1] - wide[0]) > (tight[1] - tight[0])


def test_reuse_refuses_when_the_split_changed(cfg, tmp_path, monkeypatch):
    _run(cfg, monkeypatch, GOOD, rq="rq1")
    (tmp_path / "data" / "test.jsonl").write_text(json.dumps({"text": "d c b a", "label": 1}) + "\n")
    assert reuse_rq1(cfg, FakeDetector(), ["fake"]) == 0  # same id, other text
    assert not (tmp_path / "results" / "rq3" / "deletion_fake-original.jsonl").exists()


def test_setup_guard_covers_explainer_settings(cfg):
    cfg["washing"] = {"checkpoint_dir": "washed", "lambda_expl": 1.0, "target_tokens": "stopwords"}
    cfg["detector"] = {"checkpoint_dir": "original"}
    cfg["shap"] = {"max_evals": 200}
    meta = rq3_meta(cfg, FakeDetector())
    cfg["shap"] = {"max_evals": 500}
    assert rq3_meta(cfg, FakeDetector()) != meta  # a changed SHAP budget must invalidate stored records


def test_setup_guard_covers_the_detector_name_and_window(cfg):
    cfg["washing"] = {"checkpoint_dir": "washed", "lambda_expl": 1.0, "target_tokens": "stopwords"}
    cfg["detector"] = {"checkpoint_dir": "original"}
    meta = rq3_meta(cfg, FakeDetector())

    class WideDetector(FakeDetector):
        max_length = 256

    class OtherDetector(FakeDetector):
        name = "other"

    assert rq3_meta(cfg, WideDetector()) != meta  # another window must invalidate stored records
    assert rq3_meta(cfg, OtherDetector()) != meta  # another detector must invalidate stored records


def test_reuse_refuses_when_the_detector_window_changed(cfg, tmp_path, monkeypatch):
    _run(cfg, monkeypatch, GOOD, rq="rq1")

    class WideDetector(FakeDetector):
        max_length = 256

    assert reuse_rq1(cfg, WideDetector(), ["fake"]) == 0  # another window: refuse
    assert not (tmp_path / "results" / "rq3" / "deletion_fake-original.jsonl").exists()
    assert reuse_rq1(cfg, FakeDetector(), ["fake"]) == 1  # the same window: copy


def test_line_style_separates_explainer_from_model():
    shap_washed, shap_original = _line_style("shap-washed"), _line_style("shap-original")
    assert shap_washed["color"] == shap_original["color"]  # colour = explainer
    assert shap_washed["linestyle"] != shap_original["linestyle"]  # style = model
    assert _line_style("integrated_gradients-washed")["color"] != shap_washed["color"]
    assert _line_style("random") == {"linestyle": "--"}  # RQ1/RQ2 names keep the old look
