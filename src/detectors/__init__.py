"""Detector factory + train / evaluate stages."""

from .base import Detector
from .fast_detectgpt import FastDetectGPT
from .roberta import RobertaDetector

REGISTRY = {"roberta-base": RobertaDetector, "fast-detectgpt": FastDetectGPT}


def build_detector(cfg: dict, name: str | None = None) -> Detector:
    return REGISTRY[name or cfg["detector"]["name"]](cfg)


def train_detector(cfg: dict) -> Detector:
    det = build_detector(cfg)
    det.fit()
    return det


def evaluate_detector(cfg: dict, split: str = "test") -> dict:
    """Predict on a split, print Macro-F1 (threshold 0.5) / AUROC, return the metrics."""
    import pandas as pd

    from src.evaluation.metrics import auroc, macro_f1

    det = build_detector(cfg)
    print(f"[eval-detector] load checkpoint {cfg['detector'].get('checkpoint_dir')}")
    df = pd.read_json(f"{cfg['data']['dir'].strip()}/{split}.jsonl", lines=True)
    if cfg.get("eval_detector", {}).get("n_samples"):  # first texts only, Fast-DetectGPT is slow
        df = df.head(cfg["eval_detector"]["n_samples"])
    probs = det.predict_proba(df["text"].tolist())
    y_true = df["label"].tolist()
    y_pred = [int(p >= 0.5) for p in probs]
    metrics = {"split": split, "n": len(df), "macro_f1": macro_f1(y_true, y_pred), "auroc": None}
    if len(set(y_true)) == 2:
        metrics["auroc"] = auroc(y_true, probs)  # undefined for a single-class subset (e.g. a tiny FDGP pilot head)
    auroc_str = f"{metrics['auroc']:.4f}" if metrics["auroc"] is not None else "n/a (single-class subset)"
    print(f"[eval-detector] {split} n={metrics['n']}  Macro-F1={metrics['macro_f1']:.4f}  AUROC={auroc_str}")
    return metrics
