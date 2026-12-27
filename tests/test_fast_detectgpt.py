"""Fast-DetectGPT as a second detector: construction, its window and the pipeline.

Offline: the authors' scripts and the LLM are never loaded (the tokenizer loader is replaced), so this is CI-safe.
"""

import pytest

from src.detectors import FastDetectGPT, build_detector
from src.explainers import build_explainers
from src.explainers.base import WhiteBoxDetector
from src.explainers.random_baseline import RandomExplainer
from src.explainers.shap_explainer import ShapExplainer
from tests.test_truncation import TEXT, window_tokenizer

CFG = {"detector": {"name": "fast-detectgpt"}, "fast_detectgpt": {"model": "gpt-neo-2.7B", "cache_dir": "~/hf"}}


@pytest.fixture
def no_downloads(monkeypatch):
    """Loading a tokenizer fails the test unless it opts in with `fake_tokenizer`."""

    def refuse(self):
        raise AssertionError("must not load the tokenizer here")

    monkeypatch.setattr(FastDetectGPT, "_load_tokenizer", refuse)


def fake_tokenizer(monkeypatch, **kwargs):
    monkeypatch.setattr(FastDetectGPT, "_load_tokenizer", lambda self: window_tokenizer(**kwargs))


def test_construction_loads_nothing(no_downloads):
    det = build_detector(CFG)
    assert isinstance(det, FastDetectGPT) and det.name == "fast-detectgpt"
    assert det.impl is None and not det.cache_dir.startswith("~")
    det.fit()


def test_window_is_the_scoring_models_context(monkeypatch):
    fake_tokenizer(monkeypatch, model_max_length=2048)
    assert build_detector(CFG).max_length == 2048  # GPT-Neo 2.7B / GPT-J 6B


def test_no_declared_limit_means_no_window(monkeypatch):
    fake_tokenizer(monkeypatch)  # HF's value for no limit
    det = build_detector(CFG)
    assert det.max_length is None
    assert det.visible_words(TEXT) == [True] * 5


def test_visible_words_use_the_scoring_tokenizer(monkeypatch):
    fake_tokenizer(monkeypatch, model_max_length=5)  # <s> aa bb cc </s>
    assert build_detector(CFG).visible_words(TEXT) == [True, True, True, False, False]


def test_tokenizer_is_loaded_once(monkeypatch):
    calls = []
    monkeypatch.setattr(FastDetectGPT, "_load_tokenizer", lambda self: calls.append(1) or window_tokenizer())
    det = build_detector(CFG)
    det.visible_words(TEXT)
    det.visible_words(TEXT)
    assert det.max_length is None and calls == [1]


def test_it_is_black_box_so_ig_is_skipped_and_shap_and_random_are_built(no_downloads):
    det = build_detector(CFG)
    assert not isinstance(det, WhiteBoxDetector)
    cfg = {
        "explainers": ["shap", "integrated_gradients", "random"],
        "shap": {"max_evals": 20},
        "random_explainer": {"n_draws": 2},
        "seed": 1,
    }
    explainers = build_explainers(cfg, det)
    assert set(explainers) == {"shap", "random"}
    assert isinstance(explainers["shap"], ShapExplainer) and isinstance(explainers["random"], RandomExplainer)
    assert explainers["random"].detector is det


def test_explainers_stay_inside_its_window(monkeypatch):
    fake_tokenizer(monkeypatch, model_max_length=10)  # sees aa bb cc-dd-ee ff, not gg
    det = build_detector(CFG)
    monkeypatch.setattr(det, "predict_proba", lambda texts: [0.9 if "aa" in t.split() else 0.1 for t in texts])
    draws = RandomExplainer(n_draws=3, seed=1, detector=det).explain_draws(TEXT)
    assert all(d[4] == 0 and (d[:4] != 0).all() for d in draws)
    _, values = ShapExplainer(det, max_evals=60).explain(TEXT)
    assert values[4] == 0 and values[0] > 0


def test_texts_with_nothing_to_score_get_the_neutral_probability(monkeypatch, no_downloads):
    """One-word and empty texts (nan / error in the authors' code) get the neutral probability."""
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules, "local_infer", SimpleNamespace(compute_prob_norm=lambda x, **kw: 0.25 if x == 0.0 else 0.99)
    )
    det = build_detector(CFG)
    scored = []

    def compute_prob(text):
        scored.append(text)
        return (float("nan") if text == "bad bad" else 0.8), 0.0, 0

    det.impl = SimpleNamespace(
        scoring_tokenizer=_GPTLikeTokenizer(), compute_prob=compute_prob, classifier={"mu0": 0, "sigma0": 1}
    )
    probs = det.predict_proba(["one", "", "two words", "bad bad"])
    assert probs == [
        0.25,
        0.25,
        0.8,
        0.25,
    ]
    assert scored == ["two words", "bad bad"]


class _GPTLikeTokenizer:
    """GPT-Neo's tokenizer has no special tokens, so one word can be one token."""

    model_max_length = 2048

    def __call__(self, text, truncation=True):
        return {"input_ids": list(range(len(text.split())))}


def test_none_model_max_length_means_no_window(monkeypatch):
    """A tokenizer reporting model_max_length=None must not crash the max_length property."""
    from types import SimpleNamespace

    monkeypatch.setattr(FastDetectGPT, "_load_tokenizer", lambda self: SimpleNamespace(model_max_length=None))
    assert build_detector(CFG).max_length is None
