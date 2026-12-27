# Replacement with a word proposed by a masked language model (RoBERTa fill-mask).

"""RISK: the model proposes words that FIT the context, not words that MEAN THE SAME. Antonyms ("good" -> "bad") and
other words with a different meaning are common among its top candidates. A change in the detector's score can
therefore come from a changed meaning and not only from replacing the token. Possible mitigation: keep only
candidates that are WordNet synonyms of the original word. Mention this limitation when reporting RQ2.

Window: the fill-mask call reads at most `min(detector.max_length, the fill-mask model's own context)` subwords.
When truncation would cut the masked position off, a sliding window of whole words around that position is encoded
instead, so the word is proposed from local context rather than not replaced at all (decision of 2026-12-26).
"""

from .base import Intervention

MODEL = "roberta-base"
NO_LIMIT = 1_000_000  # HF's value for "no limit" in tokenizer.model_max_length


class Replacement(Intervention):
    name = "replacement"

    def __init__(self, max_length: int | None = None):
        # the detector's window (None = no limit); capped by the fill-mask model's own context in _window()
        self.max_length = max_length
        self.tokenizer = self.model = self.device = None
        self.model_max_length = None

    def _load(self):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForMaskedLM.from_pretrained(MODEL).eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        limit = self.tokenizer.model_max_length
        self.model_max_length = limit if limit < NO_LIMIT else None

    def _window(self) -> int | None:
        """Subwords the fill-mask call may read: the detector's window, capped at the model's own context."""
        limits = [limit for limit in (self.max_length, self.model_max_length) if limit is not None]
        return min(limits) if limits else None

    def _encode(self, tokens: list[str], i: int):
        """Masked encoding for position i: the full text truncated at the window, or — when truncation cuts the
        mask off — a sliding window of whole words around i. Returns (enc, mask_position) or (None, None)."""
        mask = self.tokenizer.mask_token
        window = self._window()
        enc = self.tokenizer(
            " ".join(tokens[:i] + [mask] + tokens[i + 1 :]),
            truncation=window is not None,
            max_length=window,
            return_tensors="pt",
        )
        mask_pos = (enc.input_ids[0] == self.tokenizer.mask_token_id).nonzero()
        if len(mask_pos):
            return enc.to(self.device), int(mask_pos[0, 0])
        # the mask fell outside the window (so window is not None): shrink a span of whole words around i until
        # its untruncated encoding fits; without truncation the mask is always present
        lo, hi = 0, len(tokens)
        while True:
            enc = self.tokenizer(" ".join(tokens[lo:i] + [mask] + tokens[i + 1 : hi]), return_tensors="pt")
            if enc.input_ids.shape[1] <= window:
                mask_pos = (enc.input_ids[0] == self.tokenizer.mask_token_id).nonzero()
                if len(mask_pos):
                    return enc.to(self.device), int(mask_pos[0, 0])
            if lo == i and hi == i + 1:
                return None, None  # even the lone mask token does not fit the window
            drop = max(1, int((1 - window / enc.input_ids.shape[1]) * max(i - lo, hi - 1 - i)))
            if i - lo >= hi - 1 - i:
                lo = min(i, lo + drop)
            else:
                hi = max(i + 1, hi - drop)

    def _best_word(self, tokens: list[str], i: int) -> str | None:
        """Most probable word for position i (with only that token masked) that differs from the original."""
        import torch

        if self.model is None:
            self._load()
        enc, mask_pos = self._encode(tokens, i)
        if enc is None:  # the position does not fit even in a sliding window
            return None
        with torch.no_grad():
            logits = self.model(**enc).logits[0, mask_pos]
        for idx in logits.topk(50).indices.tolist():
            piece = self.tokenizer.decode([idx])
            # a leading space = start of a word; pieces without it are word fragments
            if piece.startswith(" ") and piece.strip().isalpha() and piece.strip().lower() != tokens[i].lower():
                return piece.strip()
        return None

    def apply(self, tokens, indices):
        change = [i for i in indices if 0 <= i < len(tokens) and tokens[i].isalpha()]
        out = list(tokens)
        for i in change:  # every word is predicted from the ORIGINAL text, only that token is masked
            word = self._best_word(tokens, i)
            if word:
                out[i] = word[0].upper() + word[1:] if tokens[i][0].isupper() else word[0].lower() + word[1:]
        return " ".join(out)
