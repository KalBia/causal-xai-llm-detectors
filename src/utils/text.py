"""Word units shared by the explainers, the washing penalty and the interventions: text.split()."""


def word_spans(text: str) -> list[tuple[int, int]]:
    """Char span (start, end) of each whitespace-separated word."""
    spans = []
    pos = 0
    for word in text.split():
        start = text.index(word, pos)
        pos = start + len(word)
        spans.append((start, pos))
    return spans
