"""RQ1 (faithfulness baseline): are top-K tokens of SHAP / IG more important than random ones?"""

from src.experiments.faithfulness import run_faithfulness


def run_rq1(cfg: dict, detector) -> dict:
    """Deletion only, all configured explainers (incl. the random baseline)."""
    return run_faithfulness(cfg, detector, intervention_names=["deletion"], rq="rq1")
