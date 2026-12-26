"""Summary tables: comprehensiveness / sufficiency per K and deletion-AUC per intervention x explainer."""

import pandas as pd


def _get(per_k: dict, k: int) -> float:
    """Summary JSON has string keys after a round-trip through disk; in-memory dicts may have int keys."""
    return per_k.get(str(k), per_k.get(k))


def build_summary_table(summary: dict, top_ks: list[int]) -> pd.DataFrame:
    """One row per 'intervention|explainer' combo per stratum ("all", plus "short"/"long" when the records
    carry the window flag); columns: deletion_auc, comp@K..., suff@K..."""
    rows = []
    for key in sorted(summary):
        iname, ename = key.split("|", 1)
        strata = [("all", summary[key])] + sorted(summary[key].get("strata", {}).items())
        for stratum, m in strata:
            row = {
                "intervention": iname,
                "explainer": ename,
                "stratum": stratum,
                "deletion_auc": round(m["deletion_auc"], 4),
            }
            for k in top_ks:
                row[f"comp@{k}"] = round(_get(m["comprehensiveness"], k), 4)
                row[f"suff@{k}"] = round(_get(m["sufficiency"], k), 4)
            rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    """Minimal pipe table (avoids a tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)
