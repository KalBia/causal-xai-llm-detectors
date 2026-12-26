"""Unit tests for the report stage (tables + curves) on a synthetic results dir. CI-safe."""

import json

import pandas as pd
import pytest

from src.reporting import run_report
from src.reporting.tables import build_summary_table, to_markdown


def _make_rq_dir(base, rq="rq1"):
    rq_dir = base / rq
    rq_dir.mkdir(parents=True)
    summary = {
        "deletion|shap": {
            "deletion_auc": 0.4,
            "comprehensiveness": {"1": 0.1, "2": 0.2},
            "sufficiency": {"1": 0.5, "2": 0.6},
        },
        "deletion|random": {
            "deletion_auc": 0.9,
            "comprehensiveness": {"1": 0.0, "2": 0.0},
            "sufficiency": {"1": 0.4, "2": 0.4},
        },
    }
    (rq_dir / f"{rq}_summary.json").write_text(json.dumps(summary))
    recs = [
        {
            "id": 0,
            "text": "a b",
            "p_full": 0.9,
            "predicted_ai": True,
            "kind": "remove",
            "p_removed": {"1": 0.5, "2": 0.3},
            "comprehensiveness": {"1": 0.4, "2": 0.6},
            "deletion_auc": 0.4,
        },
        {
            "id": 0,
            "text": "a b",
            "p_full": 0.9,
            "predicted_ai": True,
            "kind": "keep",
            "p_only_topk": {"1": 0.1, "2": 0.3},
            "sufficiency": {"1": 0.8, "2": 0.6},
        },
        {
            "id": 1,
            "text": "a b",
            "p_full": 0.9,
            "predicted_ai": True,
            "kind": "remove",
            "p_removed": {"1": 0.7, "2": 0.5},
            "comprehensiveness": {"1": 0.2, "2": 0.4},
            "deletion_auc": 0.6,
        },
        {
            "id": 1,
            "text": "a b",
            "p_full": 0.9,
            "predicted_ai": True,
            "kind": "keep",
            "p_only_topk": {"1": 0.3, "2": 0.5},
            "sufficiency": {"1": 0.6, "2": 0.4},
        },
    ]
    with (rq_dir / "deletion_shap.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return rq_dir, summary


def test_summary_table_math():
    summary = {
        "deletion|shap": {"deletion_auc": 0.4, "comprehensiveness": {"1": 0.1}, "sufficiency": {"1": 0.5}},
        "deletion|random": {"deletion_auc": 0.9, "comprehensiveness": {"1": 0.0}, "sufficiency": {"1": 0.4}},
    }
    df = build_summary_table(summary, [1])
    assert list(df.columns) == ["intervention", "explainer", "stratum", "deletion_auc", "comp@1", "suff@1"]
    shap = df[df["explainer"] == "shap"].iloc[0]
    assert shap["deletion_auc"] == 0.4 and shap["comp@1"] == 0.1 and shap["suff@1"] == 0.5
    md = to_markdown(df)
    assert md.splitlines()[0].startswith("| intervention | explainer | stratum |") and len(md.splitlines()) == 4


def test_summary_table_stratified():
    summary = {
        "deletion|shap": {
            "deletion_auc": 0.4,
            "comprehensiveness": {"1": 0.1},
            "sufficiency": {"1": 0.5},
            "strata": {
                "short": {"deletion_auc": 0.3, "comprehensiveness": {"1": 0.2}, "sufficiency": {"1": 0.4}},
                "long": {"deletion_auc": 0.5, "comprehensiveness": {"1": 0.0}, "sufficiency": {"1": 0.6}},
            },
        },
    }
    df = build_summary_table(summary, [1])
    assert len(df) == 3 and set(df["stratum"]) == {"all", "short", "long"}
    long_row = df[df["stratum"] == "long"].iloc[0]
    assert long_row["deletion_auc"] == 0.5 and long_row["comp@1"] == 0.0 and long_row["suff@1"] == 0.6


def test_run_report_writes_artifacts(tmp_path):
    pytest.importorskip("matplotlib")
    rq_dir, _ = _make_rq_dir(tmp_path)
    cfg = {"top_k": [1, 2], "experiments": {"output_dir": str(tmp_path)}}
    tables = run_report(cfg)
    assert set(tables) == {"rq1"}
    df = pd.read_csv(rq_dir / "rq1_table.csv")
    assert len(df) == 2 and set(df["explainer"]) == {"shap", "random"}
    assert (rq_dir / "rq1_table.md").exists()
    curves = pd.read_csv(rq_dir / "rq1_curves.csv")
    # mean over the two texts: remove@1 = (0.5+0.7)/2 = 0.6
    assert curves[curves["explainer"] == "shap"].iloc[0]["remove@1"] == pytest.approx(0.6)
    assert (rq_dir / "rq1_curves.png").exists()
