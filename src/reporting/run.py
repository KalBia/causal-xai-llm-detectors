"""Report stage: for each results/experiments/<rq>/ dir with a summary, write table CSV+MD, curves CSV+PNG."""

import json
from pathlib import Path

from .curves import curves_frame, load_curves, plot_curves
from .tables import build_summary_table, to_markdown


def run_report(cfg: dict) -> dict:
    exp_cfg = cfg.get("experiments") or cfg.get("explain", {})
    output_dir = Path(exp_cfg.get("output_dir", "results/experiments"))
    top_ks = sorted(cfg["top_k"])

    tables = {}
    for rq_dir in sorted(p for p in output_dir.iterdir() if p.is_dir()) if output_dir.exists() else []:
        summary_path = rq_dir / f"{rq_dir.name}_summary.json"
        if not summary_path.exists():
            print(f"[report] skipping {rq_dir.name} (no summary yet — run still in progress?)")
            continue
        summary = json.loads(summary_path.read_text())
        table = build_summary_table(summary, top_ks)
        table.to_csv(rq_dir / f"{rq_dir.name}_table.csv", index=False)
        (rq_dir / f"{rq_dir.name}_table.md").write_text(to_markdown(table) + "\n")
        curves = load_curves(rq_dir)
        curves_frame(curves).to_csv(rq_dir / f"{rq_dir.name}_curves.csv", index=False)
        plot_curves(curves, rq_dir / f"{rq_dir.name}_curves.png")
        tables[rq_dir.name] = table
        print(
            f"[report] {rq_dir.name}: {len(table)} combos -> {rq_dir.name}_table.{{csv,md}}, "
            f"{rq_dir.name}_curves.{{csv,png}} in {rq_dir}"
        )
    if not tables:
        print(f"[report] no summaries found under {output_dir}")
    return tables
