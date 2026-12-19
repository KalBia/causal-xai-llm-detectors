"""Paired differences to the original detector on the same texts, with bootstrap confidence intervals (RQ3)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tables import to_markdown

# "<model>_on_original" = cross test: that model's words, scored by the original detector
MODELS = ["control", "washed", "control_on_original", "washed_on_original"]
METRIC_KIND = {"comprehensiveness": "remove", "deletion_auc": "remove", "sufficiency": "keep"}


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean difference (texts resampled with replacement)."""
    rng = np.random.default_rng(seed)
    means = np.array([diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(n_boot)])
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def _load(path: Path) -> dict:
    records: dict = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        records.setdefault((r["id"], r["kind"]), r)  # first copy, as in the summary
    return records


def _rows(base: dict, other: dict, top_ks: list[int]):
    for metric, kind in METRIC_KIND.items():
        keys = sorted(k for k in set(base) & set(other) if k[1] == kind)
        if not keys:
            continue
        for k in [None] if metric == "deletion_auc" else top_ks:
            a = np.array([base[x][metric] if k is None else base[x][metric][str(k)] for x in keys])
            b = np.array([other[x][metric] if k is None else other[x][metric][str(k)] for x in keys])
            low, high = bootstrap_ci(b - a)
            yield {
                "metric": metric,
                "k": "" if k is None else k,
                "n": len(keys),
                "original": a.mean(),
                "other": b.mean(),
                "diff": (b - a).mean(),
                "ci_low": low,
                "ci_high": high,
            }


def report_paired(rq_dir: Path, top_ks: list[int]) -> pd.DataFrame | None:
    """diff = model - original -> <rq>_diff_table.{csv,md} and <rq>_diff_curves.png."""
    rows = []
    for path in sorted(rq_dir.glob("*-original.jsonl")):
        iname, rest = path.stem.split("_", 1)
        ename = rest.removesuffix("-original")
        base = _load(path)
        for model in MODELS:
            other = rq_dir / f"{iname}_{ename}-{model}.jsonl"
            if other.exists():
                head = {"intervention": iname, "explainer": ename, "model": model}
                rows += [{**head, **row} for row in _rows(base, _load(other), top_ks)]
    if not rows:
        return None

    df = pd.DataFrame(rows).round(4)
    stem = f"{rq_dir.name}_diff"
    df.to_csv(rq_dir / f"{stem}_table.csv", index=False)
    (rq_dir / f"{stem}_table.md").write_text(to_markdown(df) + "\n")
    _plot(df, rq_dir / f"{stem}_curves.png")
    print(f"[report] {stem}: {len(df)} rows -> {stem}_table.{{csv,md}}, {stem}_curves.png in {rq_dir}")
    return df


def _plot(df: pd.DataFrame, out_path: Path) -> None:
    """Difference to the original vs K with error bars; rows = metric, columns = explainer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["comprehensiveness", "sufficiency"]
    explainers = sorted(df["explainer"].unique())
    fig, axes = plt.subplots(2, len(explainers), figsize=(5 * len(explainers), 7), squeeze=False, sharey="row")
    for row, metric in enumerate(metrics):
        for ax, ename in zip(axes[row], explainers, strict=True):
            part = df[(df["metric"] == metric) & (df["explainer"] == ename)]
            for model, g in part.groupby("model"):
                x = g["k"].astype(int)
                err = [(g["diff"] - g["ci_low"]).clip(lower=0), (g["ci_high"] - g["diff"]).clip(lower=0)]
                ax.errorbar(x, g["diff"], yerr=err, marker="o", capsize=3, label=model)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set_title(f"{ename}: {metric}")
            ax.set_xlabel("K")
            ax.set_ylabel("model - original")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
