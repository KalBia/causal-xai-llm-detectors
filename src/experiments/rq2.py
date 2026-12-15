"""RQ2 (operator dependence): does faithfulness change with deletion vs replacement?"""

from src.experiments.faithfulness import run_faithfulness


def run_rq2(cfg: dict, detector) -> dict:
    """All interventions x all configured explainers."""
    return run_faithfulness(cfg, detector, rq="rq2")
