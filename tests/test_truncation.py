"""The detector's window (docs/truncation-decision.md): visible_word_mask and what stays inside it. Offline."""

from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from src.explainers.integrated_gradients import IntegratedGradientsExplainer
from src.explainers.random_baseline import RandomExplainer
from src.explainers.shap_explainer import ShapExplainer
from src.utils.text import detector_visible_words, visible_word_mask
from tests.test_explainers import TinyWhiteBoxDetector, _TinyTokenizer

TEXT = "aa bb cc-dd-ee ff gg"  # 5 words; the third one is 5 subwords: cc - dd - ee


def window_tokenizer(**kwargs) -> PreTrainedTokenizerFast:
    """A real fast tokenizer: <s> aa bb cc - dd - ee ff gg </s>."""
    words = ["aa", "bb", "cc", "dd", "ee", "ff", "gg", "-"]
    vocab = {t: i for i, t in enumerate(["<s>", "<pad>", "</s>", "<unk>", "<mask>", *words])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()  # "cc-dd-ee" -> cc, -, dd, -, ee
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
        mask_token="<mask>",
        **kwargs,
    )


class WindowDetector:
    """Fake detector with a window: P(AI) is high while "aa" is in the text. Remembers what it scored."""

    name = "window-fake"

    def __init__(self, max_length, tokenizer=None):
        self.max_length = max_length
        self.tokenizer = tokenizer or window_tokenizer()
        self.scored: list[str] = []

    def visible_words(self, text):
        return visible_word_mask(text, self.tokenizer, self.max_length)

    def predict_proba(self, texts):
        self.scored += texts
        return [0.9 if "aa" in t.split() else 0.1 for t in texts]


# ---------------------------------------------------------------------------------------- visible_word_mask


@pytest.mark.parametrize(
    ("max_length", "expected"),
    [
        (3, [1, 0, 0, 0, 0]),  # <s> aa </s>
        (4, [1, 1, 0, 0, 0]),
        (5, [1, 1, 1, 0, 0]),  # the third word is cut, still visible
        (8, [1, 1, 1, 0, 0]),
        (10, [1, 1, 1, 1, 0]),  # ff is the last visible word
        (11, [1, 1, 1, 1, 1]),  # everything fits
        (500, [1, 1, 1, 1, 1]),
    ],
)
def test_visible_word_mask_at_the_boundary(max_length, expected):
    mask = visible_word_mask(TEXT, window_tokenizer(), max_length)
    assert mask == [bool(x) for x in expected]
    assert mask == sorted(mask, reverse=True)  # always a prefix


def test_visible_word_mask_without_a_window_does_not_touch_the_tokenizer():
    assert visible_word_mask(TEXT, None, None) == [True] * 5
    assert visible_word_mask("", None, None) == []
    with pytest.raises(ValueError, match="tokenizer"):
        visible_word_mask(TEXT, None, 4)


def test_detector_visible_words_falls_back_to_all_words():
    assert detector_visible_words(None, TEXT) == [True] * 5
    assert detector_visible_words(SimpleNamespace(), TEXT) == [True] * 5
    assert detector_visible_words(WindowDetector(4), TEXT) == [True, True, False, False, False]


# ---------------------------------------------------------------------------------------- random baseline


def test_random_baseline_draws_only_over_visible_words():
    det = WindowDetector(max_length=10)  # sees aa bb cc-dd-ee ff, not gg
    explainer = RandomExplainer(n_draws=20, seed=3, detector=det)
    draws = explainer.explain_draws(TEXT)
    assert len(draws) == 20
    for draw in draws:
        assert len(draw) == 5 and draw[4] == 0.0 and (draw[:4] != 0).all()
        assert set(np.argsort(-np.abs(draw))[:4]) == {0, 1, 2, 3}  # top-K stays inside the window
    tokens, first = explainer.explain(TEXT)
    assert tokens == TEXT.split()
    np.testing.assert_array_equal(first, draws[0])


def test_random_baseline_is_unchanged_for_texts_that_fit():
    plain = RandomExplainer(n_draws=4, seed=3).explain_draws(TEXT)
    windowed = RandomExplainer(n_draws=4, seed=3, detector=WindowDetector(max_length=500)).explain_draws(TEXT)
    for a, b in zip(plain, windowed, strict=True):
        np.testing.assert_array_equal(a, b)


def test_random_baseline_on_a_long_text_keeps_its_top_k_inside_the_window():
    text = " ".join(["aa"] * 60)  # 60 words, the window shows 20
    det = WindowDetector(max_length=22)
    for draw in RandomExplainer(n_draws=5, seed=1, detector=det).explain_draws(text):
        assert set(np.argsort(-np.abs(draw))[:20]) == set(range(20))
        assert (draw[20:] == 0).all()


# ---------------------------------------------------------------------------------------- SHAP


def test_shap_reads_only_the_window_and_gives_the_tail_zero():
    det = WindowDetector(max_length=6)  # <s> aa bb cc ff </s>: gg is past the window
    text = "aa bb cc ff gg"
    tokens, values = ShapExplainer(det, max_evals=100).explain(text)
    assert tokens == text.split() and values.shape == (5,)
    assert values[4] == 0.0
    assert values[0] > 0  # "aa" carries the score
    assert det.scored and not any("gg" in t for t in det.scored)  # the tail never reached the detector


def test_shap_is_unchanged_when_the_whole_text_is_visible():
    text = "aa bb cc ff gg"
    windowed = ShapExplainer(WindowDetector(max_length=500), max_evals=100).explain(text)[1]

    class NoWindow:
        def predict_proba(self, texts):
            return [0.9 if "aa" in t.split() else 0.1 for t in texts]

    np.testing.assert_allclose(windowed, ShapExplainer(NoWindow(), max_evals=100).explain(text)[1])


def test_shap_handles_irregular_whitespace_inside_the_window():
    det = WindowDetector(max_length=6)  # <s> aa bb cc ff </s>
    text = "aa  bb\ncc ff gg"
    tokens, values = ShapExplainer(det, max_evals=50).explain(text)
    assert tokens == ["aa", "bb", "cc", "ff", "gg"] and values.shape == (5,)
    assert values[4] == 0.0 and values[0] > 0
    assert not any("gg" in t for t in det.scored)


# ---------------------------------------------------------------------------------------- Integrated Gradients


class CutTokenizer(_TinyTokenizer):
    """The tiny tokenizer of the IG tests, now honouring truncation."""

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None, **kwargs):
        out = super().__call__(text, return_tensors=return_tensors, **kwargs)
        if truncation and max_length is not None:
            out = {k: (v[:, :max_length] if return_tensors == "pt" else v[:max_length]) for k, v in out.items()}
        return out


def test_ig_takes_its_window_from_the_detector():
    det = TinyWhiteBoxDetector(tokenizer=CutTokenizer())
    explainer = IntegratedGradientsExplainer(det, n_steps=8)
    text = "this is great stuff today"
    assert explainer.max_length is None
    assert (explainer.explain(text)[1] != 0).all()

    det.max_length = 3
    assert explainer.max_length == 3  # read from the detector each time
    attrs = explainer.explain(text)[1]
    assert (attrs[:3] != 0).all() and (attrs[3:] == 0).all()
