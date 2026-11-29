"""
Faithfulness metrics (ERASER, DeYoung et al. 2020) and detector sanity metrics.
The faithfulness metrics take probabilities of the class the detector predicted for the full text, so they do not
need the detector itself. They are computed for an explainer and for the random baseline; compare the two.

"""


def comprehensiveness(p_full: float, p_removed: float) -> float:
    """p(full) - p(text without top-K tokens). High = tokens were necessary."""
    return p_full - p_removed


def sufficiency(p_full: float, p_only_topk: float) -> float:
    """p(full) - p(only top-K tokens). Low = tokens alone suffice."""
    return p_full - p_only_topk


def deletion_auc(ks: list[float], probs: list[float]) -> float:
    """Area under the deletion curve (prob of predicted class vs. K), trapezoidal rule. Low = faster drop."""
    if len(ks) != len(probs) or len(ks) < 2:
        raise ValueError("ks and probs need the same length, at least 2 points")
    if any(b < a for a, b in zip(ks, ks[1:], strict=False)):
        raise ValueError("ks must be sorted in ascending order")
    return sum((k2 - k1) * (p1 + p2) / 2 for k1, k2, p1, p2 in zip(ks, ks[1:], probs, probs[1:], strict=False))


def macro_f1(y_true, y_pred) -> float:
    """Macro-averaged F1 of the labels (0 = human, 1 = AI)."""
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, average="macro"))


def auroc(y_true, scores) -> float:
    """AUROC of P(AI) scores against the labels (scores, not hard labels)."""
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, scores))
