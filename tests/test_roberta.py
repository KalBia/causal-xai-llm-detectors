"""RobertaDetector.fit: the seed must be set BEFORE the model is created (regression test).

from_pretrained initializes the classification head from the global RNG, and the Trainer only
applies its seed afterwards — without an early set_seed every training run draws a different head
and the reference metrics are not reproducible (found on the cluster, 2026-12-26: retraining gave
Macro-F1 0.9208 instead of the reference 0.9489). Everything here is faked; no model, data or GPU.
"""

import json

import transformers
import transformers.data.data_collator
import transformers.models.auto.modeling_auto
import transformers.models.auto.tokenization_auto
import transformers.trainer
import transformers.trainer_utils
import transformers.training_args

from src.detectors.roberta import RobertaDetector


def _patch_lazy(monkeypatch, name, value, submodule):
    """Patch a lazily-loaded transformers name so that `from transformers import name` sees the fake.

    transformers uses a _LazyModule that resolves names through submodules and caches resolved
    objects in `_objects`, so all three lookup paths (__dict__, _objects cache, submodule) are
    patched — plain monkeypatch.setattr on the top module does not reach the from-import.
    """
    monkeypatch.setitem(transformers.__dict__, name, value)
    monkeypatch.setitem(transformers._objects, name, value)
    monkeypatch.setattr(submodule, name, value)


def _write_split(tmp_path, split):
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    with open(d / f"{split}.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"text": "a b c", "label": 1}) + "\n")


def test_fit_sets_seed_before_model_creation(tmp_path, monkeypatch):
    _write_split(tmp_path, "train")
    _write_split(tmp_path, "val")
    calls = []

    class FakeTokenizer:
        def __call__(self, texts, truncation=True, max_length=None):
            return {"input_ids": [[1, 2, 3]] * len(texts), "attention_mask": [[1, 1, 1]] * len(texts)}

        def save_pretrained(self, path):
            calls.append(("tok_save", path))

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, *a, **k):
            calls.append(("tokenizer",))
            return FakeTokenizer()

    class FakeModel:
        def to(self, *a, **k):
            return self

        def eval(self):
            return self

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, *a, **k):
            calls.append(("model",))
            return FakeModel()

    class FakeTrainer:
        def __init__(self, **kwargs):
            calls.append(("trainer",))

        def train(self):
            calls.append(("train",))

        def save_model(self, path):
            calls.append(("save", path))

    _patch_lazy(monkeypatch, "set_seed", lambda seed: calls.append(("set_seed", seed)), transformers.trainer_utils)
    _patch_lazy(monkeypatch, "AutoTokenizer", FakeAutoTokenizer, transformers.models.auto.tokenization_auto)
    _patch_lazy(
        monkeypatch, "AutoModelForSequenceClassification", FakeAutoModel, transformers.models.auto.modeling_auto
    )
    _patch_lazy(monkeypatch, "Trainer", FakeTrainer, transformers.trainer)
    _patch_lazy(
        monkeypatch, "TrainingArguments", lambda **k: calls.append(("args",)) or object(), transformers.training_args
    )
    _patch_lazy(monkeypatch, "DataCollatorWithPadding", lambda *a, **k: object(), transformers.data.data_collator)

    cfg = {
        "seed": 42,
        "data": {"dir": str(tmp_path / "data") + "/"},
        "detector": {
            "name": "roberta-base",
            "max_length": 512,
            "checkpoint_dir": str(tmp_path / "ckpt"),
            "epochs": 1,
            "batch_size": 2,
            "lr": 2e-5,
        },
    }
    RobertaDetector(cfg).fit()

    kinds = [c[0] for c in calls]
    assert ("set_seed", 42) in calls, "fit must seed from cfg['seed']"
    assert kinds.index("set_seed") < kinds.index("model"), "the seed must be set BEFORE the model (head) is created"
