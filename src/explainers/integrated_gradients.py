"""Integrated Gradients (gradient-based, white-box) via Captum. RoBERTa only."""

import numpy as np
import torch
from captum.attr import LayerIntegratedGradients
from numpy.typing import NDArray

from src.utils.text import subword_words, word_spans

from .base import Explainer, WhiteBoxDetector


class IntegratedGradientsExplainer(Explainer):
    """Integrated Gradients over the input embedding layer. Subword attributions summed into words."""

    name = "integrated_gradients"

    def __init__(self, detector, n_steps: int = 50, baseline: str = "pad"):
        if not isinstance(detector, WhiteBoxDetector):
            raise TypeError(
                f"integrated_gradients requires a white-box detector (e.g. RoBERTa), got {type(detector).__name__}"
            )
        if detector.model is None:
            raise TypeError(
                f"integrated_gradients requires a white-box detector with a loaded model,"
                f" got {type(detector).__name__} with model=None (load the checkpoint first)"
            )

        if baseline != "pad":
            raise ValueError(f"unsupported baseline: {baseline!r}")

        self.detector = detector
        self.n_steps = n_steps
        self._lig = LayerIntegratedGradients(self._forward, detector.model.get_input_embeddings())

    @property
    def max_length(self) -> int | None:
        """The detector's window, words past it keep attribution 0."""
        return getattr(self.detector, "max_length", None)

    @property
    def _device(self):
        return getattr(self.detector, "device", None) or next(self.detector.model.parameters()).device

    def _forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.detector.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        return logits[:, 1]  # logit of the "AI-generated" class

    def explain(self, text: str) -> tuple[list[str], NDArray[np.float64]]:
        tokenizer = self.detector.tokenizer
        enc = tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=self.max_length is not None,
            max_length=self.max_length,
        )
        input_ids = enc["input_ids"].to(self._device)
        attention_mask = enc["attention_mask"].to(self._device)
        offsets = enc["offset_mapping"][0].tolist()
        baseline_ids = torch.full_like(input_ids, tokenizer.pad_token_id)
        attrs = self._lig.attribute(
            inputs=input_ids,
            baselines=baseline_ids,
            additional_forward_args=attention_mask,
            n_steps=self.n_steps,
            internal_batch_size=8,  # chunk the n_steps so activations don't OOM on texts that fill the window
        )
        token_attrs = attrs.sum(dim=-1)[0].detach().cpu().numpy()  # one value per subword
        words = text.split()
        word_attrs = np.zeros(len(words), dtype=np.float64)
        for word_index, attr in zip(subword_words(offsets, word_spans(text)), token_attrs, strict=False):
            if word_index is not None:  # skip special tokens; truncated words keep attribution 0
                word_attrs[word_index] += attr
        return words, word_attrs
