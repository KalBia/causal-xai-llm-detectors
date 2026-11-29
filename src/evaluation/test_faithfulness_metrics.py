import pytest

from src.evaluation.metrics import auroc, comprehensiveness, deletion_auc, macro_f1, sufficiency


def test_comprehensiveness_and_sufficiency():
    assert comprehensiveness(0.9, 0.4) == pytest.approx(0.5)
    assert sufficiency(0.9, 0.8) == pytest.approx(0.1)


def test_deletion_auc():
    assert deletion_auc([0, 1], [1.0, 0.0]) == pytest.approx(0.5)  # triangle
    assert deletion_auc([0, 0.5, 1], [0.8, 0.8, 0.8]) == pytest.approx(0.8)  # flat curve = its height
    assert deletion_auc([0, 10, 20], [0.9, 0.5, 0.1]) == pytest.approx(10.0)  # not normalised by the range of K


def test_deletion_auc_rejects_bad_input():
    with pytest.raises(ValueError):
        deletion_auc([1], [0.5])
    with pytest.raises(ValueError):
        deletion_auc([0, 1], [0.5])
    with pytest.raises(ValueError):
        deletion_auc([1, 0], [0.5, 0.4])


def test_detector_metrics():
    pytest.importorskip("sklearn")
    assert macro_f1([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert macro_f1([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.5)
    assert auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
