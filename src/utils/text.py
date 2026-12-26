"""Word units shared by the explainers, the washing penalty and the interventions: text.split().

The explainers, `src/interventions` and the top-K bookkeeping all address tokens by their index in
`text.split()`, while the detector works on subwords. Mapping between the two lives here, in one place, so
that the explainers and the washing penalty cannot drift apart - and so that the question of which words
the model actually sees (see docs/truncation-decision.md) has a single place to be answered.
"""


def word_spans(text: str) -> list[tuple[int, int]]:
    """Char span (start, end) of each whitespace-separated word."""
    spans = []
    pos = 0
    for word in text.split():
        start = text.index(word, pos)
        pos = start + len(word)
        spans.append((start, pos))
    return spans


def subword_words(offsets, spans: list[tuple[int, int]]) -> list[int | None]:
    """Index in `spans` of the word each subword belongs to; None for special and padding tokens.

    `offsets` are a tokenizer's `offset_mapping` for one text: a (start, end) char span per subword, in
    ascending order, where special and padding tokens carry an empty span. A subword belongs to the first word
    its span overlaps. Words past the tokenizer's truncation limit appear in no subword, which is exactly how
    the caller can tell them apart.
    """
    out: list[int | None] = []
    first = 0  # spans before this one ended before the current subword: they can no longer match
    for start, end in offsets:
        if end <= start:  # special tokens like <s>, and padding
            out.append(None)
            continue
        while first < len(spans) and spans[first][1] <= start:
            first += 1
        index = None
        for i in range(first, len(spans)):
            word_start, word_end = spans[i]
            if word_start >= end:  # spans are sorted: no later word can overlap either
                break
            if start < word_end and end > word_start:
                index = i
                break
        out.append(index)
    return out


def visible_word_mask(text: str, tokenizer, max_length: int | None) -> list[bool]:
    """True for each word of `text` that lies in the first `max_length` subwords (the detector's window).

    The visible words are a prefix of the text; a word cut by the window counts as visible. None = no window.
    """
    spans = word_spans(text)
    if max_length is None:
        return [True] * len(spans)
    if tokenizer is None:
        raise ValueError("need a tokenizer to find the words inside the window")
    enc = tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True)
    seen = {i for i in subword_words(enc["offset_mapping"], spans) if i is not None}
    mask = [i in seen for i in range(len(spans))]
    assert mask == sorted(mask, reverse=True), "the visible words of a text must be a prefix"
    return mask


def detector_visible_words(detector, text: str) -> list[bool]:
    """`visible_word_mask` for a detector; no window (or no detector) means every word is visible."""
    ask = getattr(detector, "visible_words", None)
    return ask(text) if ask is not None else [True] * len(text.split())
