"""SHAP (Partition Explainer): perturbation-based, black-box, word-level."""

import numpy as np
from numpy.typing import NDArray
from shap import maskers
from shap.explainers import PartitionExplainer

from src.utils.text import detector_visible_words, word_spans

from .base import Explainer


class _WordTokenizer:
    """Minimal HF-style tokenizer for shap.maskers.Text: whitespace, word-level tokens.

    shap's Text masker requires the HF PreTrainedTokenizer subset: __call__ returns
    a dict with "input_ids" and, when asked, "offset_mapping" (char span per token).
    """

    def __call__(self, text: str, return_offsets_mapping: bool = False) -> dict:
        tokens = text.split()
        result = {"input_ids": list(range(len(tokens)))}

        if return_offsets_mapping:
            result["offset_mapping"] = word_spans(text)

        return result


class ShapExplainer(Explainer):
    """Word-level SHAP Partition Explainer over detector.predict_proba = P(AI), on the detector's window."""

    name = "shap"

    def __init__(self, detector, mask_token: str = "[MASK]", max_evals: int = 500):
        self.detector = detector
        masker = maskers.Text(_WordTokenizer(), mask_token=mask_token)
        self._explainer = PartitionExplainer(self._model_fn, masker)
        self.max_evals = max_evals

    def _model_fn(self, texts) -> NDArray[np.float64]:
        # shap hands us masked texts as strings, score each with the detector
        return np.asarray(self.detector.predict_proba([str(t) for t in texts]), dtype=np.float64)

    def explain(self, text: str) -> tuple[list[str], NDArray[np.float64]]:
        """SHAP values for the words inside the window, 0 for the rest."""
        tokens = text.split()
        values = np.zeros(len(tokens), dtype=np.float64)
        visible = detector_visible_words(self.detector, text)
        n_visible = sum(visible)
        assert all(visible[:n_visible]), "the visible words of a text must be a prefix"
        if n_visible:
            # cut the text after the last visible word
            head = text if n_visible == len(tokens) else text[: word_spans(text)[n_visible - 1][1]]
            sv = self._explainer([head], max_evals=self.max_evals, silent=True)
            head_values = np.asarray(sv.values, dtype=np.float64).reshape(-1)
            assert head_values.shape[0] == n_visible, f"shap returned {head_values.shape[0]} values, {n_visible} words"
            values[:n_visible] = head_values
        return tokens, values
