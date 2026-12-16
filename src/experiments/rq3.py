"""RQ3 (explanation washing): same predictions, different explanations - do causal tests tell them apart?"""

import json
from pathlib import Path

from src.experiments.faithfulness import run_cross_test, run_faithfulness
from src.experiments.reuse import reuse_rq1
from src.washing.compare import compare
from src.washing.gate import check_gate
from src.washing.train import control_config, train_washed, washing_meta

EXPLAINERS = ["shap", "integrated_gradients", "random"]
INTERVENTIONS = ["deletion"]  # operator dependence is RQ2's question


def _check_same_setup(cfg: dict) -> None:
    """Resuming skips finished texts: refuse if the washed model, explainers or interventions changed."""
    path = Path(cfg["experiments"]["output_dir"]) / "rq3" / "rq3_washing_meta.json"
    meta = {**washing_meta(cfg), "explainers": EXPLAINERS, "interventions": INTERVENTIONS}
    if path.exists() and json.loads(path.read_text()) != meta:
        raise RuntimeError(f"{path.parent} holds results of another RQ3 setup; move or delete it first")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2) + "\n")


def run_rq3(cfg: dict, detector) -> None:
    """The whole RQ3: train control and washed, compare them with the original, check the agreement gate,
    then run the faithfulness tests and the cross test."""
    if getattr(detector, "model", None) is None and hasattr(detector, "load"):
        detector.load()
    control = train_washed(control_config(cfg), detector)
    washed = train_washed(cfg, detector)

    control_summary = compare(control_config(cfg), detector, control, variant="control")
    check_gate(cfg, control_summary, enforce=False)  # the control is a reference, it never blocks the run
    check_gate(cfg, compare(cfg, detector, washed))

    _check_same_setup(cfg)  # after the gate: a rejected washed model leaves no results behind
    if cfg["washing"].get("reuse_rq1"):
        reuse_rq1(cfg, detector, EXPLAINERS)
    for label, det in (("original", detector), ("control", control), ("washed", washed)):
        print(f"[rq3] faithfulness of {label} detector")
        run_faithfulness(cfg, det, EXPLAINERS, INTERVENTIONS, rq="rq3", label=label)
    # cross test: words chosen by the fine-tuned models, scored by the original one (random would be identical)
    run_cross_test(cfg, detector, [e for e in EXPLAINERS if e != "random"], ["control", "washed"])
