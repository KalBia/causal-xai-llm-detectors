"""Prediction-agreement gate: faithfulness of a "washed" model only means something if it decides the same."""

DEFAULTS = {"min_agreement": 0.98, "max_f1_drop": 0.01, "enforce": True}


def gate_failures(cfg: dict, summary: dict) -> list[str]:
    """Reasons why the compared model does not count as making the same decisions (empty list = passed)."""
    gate = {**DEFAULTS, **cfg["washing"].get("gate", {})}
    pred = summary["predictions"]
    failures = []
    for key in ("full_texts", "perturbed_texts"):
        if pred[key]["agreement"] < gate["min_agreement"]:
            failures.append(f"agreement on {key} {pred[key]['agreement']:.3f} < {gate['min_agreement']}")
    drop = pred["original"]["macro_f1"] - pred["washed"]["macro_f1"]
    if drop > gate["max_f1_drop"]:
        failures.append(f"Macro-F1 drop {drop:.3f} > {gate['max_f1_drop']}")
    return failures


def check_gate(cfg: dict, summary: dict, enforce: bool | None = None) -> None:
    """Print the outcome; raise if it failed and the gate is enforced."""
    if enforce is None:
        enforce = cfg["washing"].get("gate", {}).get("enforce", DEFAULTS["enforce"])
    failures = gate_failures(cfg, summary)
    name = summary.get("variant", "washed")
    if not failures:
        print(f"[gate] {name}: passed")
        return
    message = f"[gate] {name}: FAILED ({'; '.join(failures)})"
    if enforce:
        raise RuntimeError(f"{message}. Tune washing.lambda_expl / lr, or set washing.gate.enforce: false.")
    print(f"{message} - continuing, the gate is not enforced")
