"""RQ3 (explanation washing): same predictions, different explanations - do causal tests tell them apart?"""

import json
from pathlib import Path

from src.experiments.faithfulness import run_cross_test, run_faithfulness
from src.experiments.reuse import reuse_rq1
from src.utils.jsonio import write_json_atomic
from src.washing.compare import compare
from src.washing.gate import check_gate
from src.washing.train import control_config, train_washed, washing_meta

EXPLAINERS = ["shap", "integrated_gradients", "random"]
INTERVENTIONS = ["deletion"]  # operator dependence is RQ2's question


def rq3_meta(cfg: dict, detector) -> dict:
    """Everything the stored records depend on: the washed model, the detector (name + window), the explainers
    and their settings.

    Records of different setups must never be mixed, because every number in the report is a comparison
    between models measured the same way.
    """
    settings = {name: cfg.get(name) for name in ("shap", "integrated_gradients", "random_explainer")}
    return {
        **washing_meta(cfg),
        "detector": {"name": getattr(detector, "name", None), "max_length": getattr(detector, "max_length", None)},
        "explainers": EXPLAINERS,
        "interventions": INTERVENTIONS,
        "top_k": sorted(cfg["top_k"]),
        "split": cfg["experiments"].get("split", "test"),
        "explainer_settings": settings,
    }


def _meta_path(cfg: dict) -> Path:
    return Path(cfg["experiments"]["output_dir"]) / "rq3" / "rq3_washing_meta.json"


def _check_same_setup(cfg: dict, detector) -> None:
    """Resuming skips finished texts: refuse if anything the records depend on changed. Called before training,
    so a mismatch costs nothing."""
    path = _meta_path(cfg)
    if path.exists() and json.loads(path.read_text()) != rq3_meta(cfg, detector):
        raise RuntimeError(f"{path.parent} holds results of another RQ3 setup; move or delete it first")


def _store_setup(cfg: dict, detector) -> None:
    """Record the setup, once the washed model has passed the gate and results are about to be written."""
    path = _meta_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, rq3_meta(cfg, detector))


def run_rq3(cfg: dict, detector) -> None:
    """The whole RQ3: train control and washed, compare them with the original, check the agreement gate,
    then run the faithfulness tests and the cross test."""
    _check_same_setup(cfg, detector)  # fail before the hours of training and explaining, not after
    if getattr(detector, "model", None) is None and hasattr(detector, "load"):
        detector.load()
    control = train_washed(control_config(cfg), detector)
    washed = train_washed(cfg, detector)

    control_summary = compare(control_config(cfg), detector, control, variant="control")
    check_gate(cfg, control_summary, enforce=False)  # the control is a reference, it never blocks the run
    check_gate(cfg, compare(cfg, detector, washed))

    _store_setup(cfg, detector)  # after the gate: a rejected washed model leaves no results behind
    if cfg["washing"].get("reuse_rq1"):
        reuse_rq1(cfg, detector, EXPLAINERS)
    for label, det in (("original", detector), ("control", control), ("washed", washed)):
        print(f"[rq3] faithfulness of {label} detector")
        run_faithfulness(cfg, det, EXPLAINERS, INTERVENTIONS, rq="rq3", label=label)
    # cross test: words chosen by the fine-tuned models, scored by the original one (random would be identical)
    run_cross_test(cfg, detector, [e for e in EXPLAINERS if e != "random"], ["control", "washed"])
