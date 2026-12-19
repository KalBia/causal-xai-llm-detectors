"""Shared word/subword mapping (src/utils/text.py), used by the explainers and the washing penalty. CI-safe.

The fast mapping walks a pointer over the word spans. These tests pin it against a naive full scan, because
a silent mismatch would move attributions onto the wrong words in both IG and the washing penalty at once.
"""

import random

import pytest

from src.utils.text import subword_words, word_spans


def _naive(offsets, spans):
    """Reference: for each subword, the first word its char span overlaps."""
    out = []
    for start, end in offsets:
        if end <= start:
            out.append(None)
            continue
        hit = None
        for i, (word_start, word_end) in enumerate(spans):
            if start < word_end and end > word_start:
                hit = i
                break
        out.append(hit)
    return out


def test_word_spans_match_split():
    text = "  the   cat, is\tfine  "
    assert [text[a:b] for a, b in word_spans(text)] == text.split()


def test_subword_words_maps_pieces_to_words():
    text = "the cat"  # spans: the=(0,3), cat=(4,7)
    offsets = [(0, 0), (0, 1), (1, 3), (4, 7), (0, 0)]  # <s>, "t", "he", "cat", padding
    assert subword_words(offsets, word_spans(text)) == [None, 0, 0, 1, None]


def test_subword_words_leaves_truncated_words_out():
    text = "alpha beta gamma"
    offsets = [(0, 0), (0, 5), (6, 10)]  # the tokenizer stopped before "gamma"
    mapped = subword_words(offsets, word_spans(text))
    assert mapped == [None, 0, 1]
    assert 2 not in mapped  # the caller can tell the model never saw the third word


def test_subword_words_handles_no_words_and_no_subwords():
    assert subword_words([(0, 0)], []) == [None]
    assert subword_words([], word_spans("a b")) == []


@pytest.mark.parametrize("seed", range(5))
def test_subword_words_matches_a_full_scan(seed):
    """Random texts and offsets, including gaps, empty spans and spans past the end of the text."""
    rng = random.Random(seed)
    for _ in range(300):
        text = " ".join(
            "".join(rng.choice("ab ,.") for _ in range(rng.randint(1, 6))) for _ in range(rng.randint(1, 8))
        )
        spans = word_spans(text)
        offsets, pos = [(0, 0)], 0
        for _ in range(rng.randint(0, 15)):
            start = pos + rng.randint(0, 2)
            end = start + rng.randint(0, 3)
            offsets.append((start, end))
            pos = max(pos, end)
        offsets += [(0, 0)] * rng.randint(0, 3)  # padding
        assert subword_words(offsets, spans) == _naive(offsets, spans)
