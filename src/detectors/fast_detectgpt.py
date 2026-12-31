"""Fast-DetectGPT (zero-shot, optional): wrapper around the code in external/fast-detect-gpt.

Needs a GPU (about 16 GB), `just submodules` and the packages `datasets`, `matplotlib`, `scipy`, `scikit-learn`, `tqdm`.
The probabilities are approximate, because the calibration was not fitted on M4. Black-box only (no `model` /
`tokenizer`), so no Integrated Gradients and no washing.

Window: the authors' code truncates at the scoring tokenizer's `model_max_length` (2048 for GPT-Neo 2.7B), and
`max_length` is read from there. A text with fewer than 2 tokens (the "keep only the top-1 word" variant) cannot be
scored, the authors' code gives nan: it gets the probability of criterion 0 instead.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

from src.utils.text import visible_word_mask

from .base import Detector

# Repo-root anchored: sys.path entries are CWD-relative, a bare relative path breaks on chdir.
SCRIPTS = Path(__file__).resolve().parents[2] / "external" / "fast-detect-gpt" / "scripts"
NO_LIMIT = 1_000_000  # HF's value for "no limit"


class FastDetectGPT(Detector):
    name = "fast-detectgpt"

    def __init__(self, cfg: dict):
        self.cfg = cfg.get("fast_detectgpt", {})
        self.model_name = self.cfg.get("model", "gpt-neo-2.7B")  # sampling = scoring model
        self.cache_dir = str(Path(self.cfg.get("cache_dir", "~/.cache/huggingface")).expanduser())
        self.impl = None  # the authors' class, loads the LLM
        self._tokenizer = None
        self._neutral = None  # P(AI) at criterion 0

    def _authors_code(self) -> None:
        if str(SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SCRIPTS))

    def _load_tokenizer(self):
        """Only the tokenizer, so the window is known without loading the LLM."""
        self._authors_code()
        from model import load_tokenizer

        return load_tokenizer(self.model_name, self.cache_dir)

    def _scoring_tokenizer(self):
        if self.impl is not None:
            return self.impl.scoring_tokenizer
        if self._tokenizer is None:
            self._tokenizer = self._load_tokenizer()
        return self._tokenizer

    @property
    def max_length(self) -> int | None:
        limit = self._scoring_tokenizer().model_max_length
        return limit if limit is not None and limit < NO_LIMIT else None

    def visible_words(self, text: str) -> list[bool]:
        return visible_word_mask(text, self._scoring_tokenizer(), self.max_length)

    def fit(self):
        print(f"[train] {self.name}: zero-shot, nothing to train")

    def _neutral_prob(self) -> float:
        if self._neutral is None:
            from local_infer import compute_prob_norm

            self._neutral = float(compute_prob_norm(0.0, **self.impl.classifier))
            print(f"[{self.name}] text with < 2 tokens, using P(AI)={self._neutral:.3f}")
        return self._neutral

    def _prob(self, text: str) -> float:
        if len(self._scoring_tokenizer()(text, truncation=True)["input_ids"]) < 2:
            return self._neutral_prob()
        prob = float(self.impl.compute_prob(text)[0])
        return prob if math.isfinite(prob) else self._neutral_prob()

    def predict_proba(self, texts):
        if self.impl is None:
            import torch

            self._authors_code()
            from local_infer import FastDetectGPT as Authors

            self.impl = Authors(
                SimpleNamespace(
                    sampling_model_name=self.model_name,
                    scoring_model_name=self.model_name,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    cache_dir=self.cache_dir,
                )
            )
        return [self._prob(t) for t in texts]
