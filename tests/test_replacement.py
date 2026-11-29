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
