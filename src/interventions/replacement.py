# Replacement with a word proposed by a masked language model (RoBERTa fill-mask).

"""RISK: the model proposes words that FIT the context, not words that MEAN THE SAME. Antonyms ("good" -> "bad") and
other words with a different meaning are common among its top candidates. A change in the detector's score can
therefore come from a changed meaning and not only from replacing the token. Possible mitigation: keep only
candidates that are WordNet synonyms of the original word. Mention this limitation when reporting RQ2.
"""

from .base import Intervention

MODEL = "roberta-base"


class Replacement(Intervention):
    name = "replacement"

    def __init__(self):
        self.tokenizer = self.model = self.device = None

    def _load(self):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForMaskedLM.from_pretrained(MODEL).eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def _best_word(self, tokens: list[str], i: int) -> str | None:
        """Most probable word for position i (with only that token masked) that differs from the original."""
        import torch

        if self.model is None:
            self._load()
        text = " ".join(tokens[:i] + [self.tokenizer.mask_token] + tokens[i + 1 :])
        enc = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        mask_pos = (enc.input_ids[0] == self.tokenizer.mask_token_id).nonzero()
        if len(mask_pos) == 0:  # the position was cut off by truncation
            return None
        with torch.no_grad():
            logits = self.model(**enc).logits[0, mask_pos[0, 0]]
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
