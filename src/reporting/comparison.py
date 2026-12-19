"""Table and plot: original vs control / washed (<rq_dir>/<run>/summary.json from src.washing.compare)."""

import json
from pathlib import Path

import pandas as pd

from .tables import to_markdown


def report_comparison(rq_dir: Path, top_ks: list[int]) -> pd.DataFrame | None:
    """One row per run x explainer -> <rq>_comparison_table.{csv,md} and <rq>_comparison_curves.png."""
    rows = []
    for path in sorted(rq_dir.glob("*/summary.json")):
        s = json.loads(path.read_text())
        pred = s["predictions"]
        for ename, e in sorted(s["explanations"].items()):
            row = {
                "model": s.get("variant", "washed"),  # compared with the original
                "run": path.parent.name,
                "lambda_expl": s["washing"]["lambda_expl"],
                "explainer": ename,
                "n": s["n"],
                "agreement": pred["full_texts"]["agreement"],
                "agreement_perturbed": pred["perturbed_texts"]["agreement"],
                "f1_original": pred["original"]["macro_f1"],
                "f1_compared": pred["washed"]["macro_f1"],
                "spearman": e["spearman"],
                "target_share_original": e["target_share_original"],
                "target_share_compared": e["target_share_washed"],
            }
            row.update({f"jaccard@{k}": e["jaccard"][str(k)] for k in top_ks if str(k) in e["jaccard"]})
            rows.append(row)
    if not rows:
        return None

    df = pd.DataFrame(rows).round(4)
    stem = f"{rq_dir.name}_comparison"
    df.to_csv(rq_dir / f"{stem}_table.csv", index=False)
    (rq_dir / f"{stem}_table.md").write_text(to_markdown(df) + "\n")
    _plot(df, rq_dir / f"{stem}_curves.png")
    print(f"[report] {stem}: {len(df)} rows -> {stem}_table.{{csv,md}}, {stem}_curves.png in {rq_dir}")
    return df


def _plot(df: pd.DataFrame, out_path: Path) -> None:
    """Overlap of the top-K words of the original and the washed detector (1 = same explanation)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = [c for c in df.columns if c.startswith("jaccard@")]
    ks = [int(c.split("@")[1]) for c in columns]
    fig, ax = plt.subplots(figsize=(7, 4))
    for _, row in df.iterrows():
        ax.plot(
            ks,
            [row[c] for c in columns],
            marker="o",
            linestyle=":" if row["model"] == "control" else "-",
            label=f"{row['explainer']}, {row['model']} (lambda={row['lambda_expl']})",
        )
    ax.set_title("top-K overlap with the original detector")
    ax.set_xlabel("K")
    ax.set_ylabel("Jaccard")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
