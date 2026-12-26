import pytest

from src.interventions.replacement import Replacement

PROPOSALS = {"big": "large", "quick": "fast"}


@pytest.fixture
def fake_model(monkeypatch):
    """Plug in a tiny table instead of RoBERTa, so these tests need no model or download."""

    def fake_best_word(self, tokens, i):
        assert tokens[i].isalpha(), "punctuation and numbers must not be sent to the model"
        return PROPOSALS.get(tokens[i].lower())

    monkeypatch.setattr(Replacement, "_best_word", fake_best_word)


def test_replaces_only_chosen_tokens(fake_model):
    assert Replacement().apply(["a", "big", "quick", "dog"], [1]) == "a large quick dog"


def test_keeps_token_without_proposal(fake_model):
    assert Replacement().apply(["a", "dog"], [1]) == "a dog"


def test_keeps_capital_letter(fake_model):
    assert Replacement().apply(["Big", "dog"], [0]) == "Large dog"


def test_skips_punctuation_and_out_of_range(fake_model):
    assert Replacement().apply(["big", ",", "1"], [1, 2, 7]) == "big , 1"


def test_no_indices_returns_same_text_without_loading_model(monkeypatch):
    monkeypatch.setattr(Replacement, "_load", lambda self: pytest.fail("model must not be loaded"))
    assert Replacement().apply(["a", "big", "dog"], []) == "a big dog"


# ----------------------------------------------------------------------------- the window and the sliding window

import torch
from types import SimpleNamespace

from src.interventions import build_interventions

WORDS = ["aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh", "ii", "jj"]  # 10 words, one subword each


class FakeEnc(dict):
    def __getattr__(self, key):
        return self[key]

    def to(self, device):
        return self


class FakeTokenizer:
    """One subword per word plus <s>/</s>; the mask is subword 0, word w starts with letter chr(97+id-10)."""

    mask_token = "<mask>"
    mask_token_id = 0

    def __init__(self, model_max_length=512):
        self.model_max_length = model_max_length

    def __call__(self, text, truncation=False, max_length=None, return_tensors=None):
        ids = [1] + [0 if t == self.mask_token else 10 + ord(t[0]) - 97 for t in text.split()] + [2]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return FakeEnc(input_ids=torch.tensor([ids]))

    def decode(self, ids):
        return " large" if ids == [42] else " x"


class FakeModel:
    """Favours token 42 (" large") at every position; records what it was fed."""

    def __init__(self):
        self.seen = []

    def __call__(self, input_ids):
        self.seen.append(input_ids[0].tolist())
        logits = torch.full((1, input_ids.shape[1], 100), -10.0)
        logits[0, :, 42] = 10.0
        return SimpleNamespace(logits=logits)


@pytest.fixture
def fake_fillmask(monkeypatch):
    def load(self):
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel()
        self.device = torch.device("cpu")
        self.model_max_length = self.tokenizer.model_max_length

    monkeypatch.setattr(Replacement, "_load", load)


def test_window_is_the_detector_limit_capped_by_the_model(fake_fillmask):
    det = Replacement(max_length=7)
    det._load()
    assert det._window() == 7
    capped = Replacement(max_length=10**9)
    capped._load()
    assert capped._window() == 512  # the fill-mask model's own context wins
    plain = Replacement()
    plain._load()
    assert plain._window() == 512


def test_build_interventions_passes_the_detector_window():
    det = SimpleNamespace(max_length=7)
    assert build_interventions({"interventions": ["replacement"]}, detector=det)["replacement"].max_length == 7
    assert build_interventions({"interventions": ["replacement"]})["replacement"].max_length is None


def test_mask_inside_the_window_uses_the_full_text(fake_fillmask):
    det = Replacement(max_length=512)
    out = det.apply(WORDS, [1])
    assert out.split()[1] == "large"
    seen = det.model.seen[0]
    assert len(seen) == 12  # the whole text: 10 words + <s> + </s>
    assert 0 in seen  # the mask is in it


def test_mask_beyond_the_window_gets_a_sliding_window(fake_fillmask):
    det = Replacement(max_length=6)  # <s> + 4 words + </s> fit; the mask at word 8 does not
    out = det.apply(WORDS, [8])
    assert out.split()[8] == "large"  # replaced from local context, not left unchanged
    seen = det.model.seen[0]
    assert len(seen) <= 6 and 0 in seen  # fits the window, mask present
    assert 10 not in seen  # word "aa" (position 0) is NOT in the local context
    assert 10 + ord("h") - 97 in seen  # but a neighbour of position 8 is


def test_position_that_fits_in_no_window_keeps_the_original_word(fake_fillmask):
    det = Replacement(max_length=2)  # even <s> <mask> </s> (3 subwords) does not fit
    assert det.apply(WORDS, [5]) == " ".join(WORDS)
