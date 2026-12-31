"""Deletion/sufficiency curves from the per-text experiment JSONL records, plus plots."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.jsonio import iter_jsonl


def load_curves(out_dir: Path) -> dict:
    """From *_*.jsonl records in out_dir: intervention -> explainer -> kind -> {K: mean p over texts}."""
    curves: dict = {}
    for path in sorted(out_dir.glob("*_*.jsonl")):
        iname, ename = path.stem.split("_", 1)  # intervention names have no "_"; explainer names may
        acc: dict[tuple[str, int], list[float]] = {}
        for r in iter_jsonl(path):
            pmap = r.get("p_removed") or r.get("p_only_topk")
            for k, p in pmap.items():
                acc.setdefault((r["kind"], int(k)), []).append(float(p))
        for (kind, k), ps in acc.items():
            curves.setdefault(iname, {}).setdefault(ename, {}).setdefault(kind, {})[k] = float(np.mean(ps))
    return curves


def curves_frame(curves: dict) -> pd.DataFrame:
    """Flat table: one row per intervention|explainer, columns '<kind>@<K>' with mean probabilities."""
    rows = []
    for iname, explainers in sorted(curves.items()):
        for ename, kinds in sorted(explainers.items()):
            row: dict = {"intervention": iname, "explainer": ename}
            for kind, per_k in kinds.items():
                for k, p in sorted(per_k.items()):
                    row[f"{kind}@{k}"] = round(p, 4)
            rows.append(row)
    return pd.DataFrame(rows)


def _line_style(ename: str) -> dict:
    """RQ3 names are "<explainer>-<model>": colour by explainer, line style by model. Else random is dashed."""
    base, _, model = ename.partition("-")
    if not model:
        return {"linestyle": "--" if base == "random" else "-"}
    colors = {"shap": "C0", "integrated_gradients": "C1", "random": "C7"}
    styles = {
        "original": "-",
        "control": ":",
        "washed": "--",
        "control_on_original": "-.",
        "washed_on_original": (0, (1, 1)),
    }
    return {"color": colors.get(base), "linestyle": styles.get(model, "-.")}


def plot_curves(curves: dict, out_path: Path) -> None:
    """One figure with a subplot per intervention; deletion curve (mean P of predicted class vs K),
    one line per explainer, random baseline dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    interventions = sorted(curves)
    if not interventions:
        print("[report] no records to plot curves from")
        return
    fig, axes = plt.subplots(1, len(interventions), figsize=(6 * len(interventions), 4), squeeze=False)
    for ax, iname in zip(axes[0], interventions, strict=True):
        for ename, kinds in sorted(curves[iname].items()):
            if "remove" not in kinds:
                continue
            ks = sorted(kinds["remove"])
            ax.plot(ks, [kinds["remove"][k] for k in ks], marker="o", label=ename, **_line_style(ename))
        ax.set_title(f"{iname}: deletion curve")
        ax.set_xlabel("K (top tokens ablated)")
        ax.set_ylabel("P(predicted class)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
