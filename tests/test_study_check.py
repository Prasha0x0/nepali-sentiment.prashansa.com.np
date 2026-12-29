import copy
import json
from pathlib import Path

import pytest

from sentiment.study import check_study
from sentiment.verification import compare_numeric


@pytest.fixture
def canonical():
    return json.loads(Path("results/study.json").read_text())


def test_accepts_cpu_roc_auc_drift(canonical):
    regenerated = copy.deepcopy(canonical)
    regenerated["saved"]["Bi-LSTM"]["metrics"]["ROC-AUC"] = 0.700234736164912
    check_study(regenerated, canonical)
    assert canonical["saved"]["Bi-LSTM"]["metrics"]["ROC-AUC"] == 0.7002326196015337


@pytest.mark.parametrize("value", [0.70035, float("nan"), float("inf"), True])
def test_rejects_invalid_roc_auc(canonical, value):
    regenerated = copy.deepcopy(canonical)
    regenerated["saved"]["Bi-LSTM"]["metrics"]["ROC-AUC"] = value
    with pytest.raises(ValueError, match="saved/Bi-LSTM/metrics/ROC-AUC"):
        check_study(regenerated, canonical)


def test_accepts_drift_in_other_computed_metrics(canonical):
    regenerated = copy.deepcopy(canonical)
    regenerated["saved"]["Bi-LSTM"]["metrics"]["Macro F1"] += 1e-7
    regenerated["saved"]["Bi-LSTM"]["paired_difference"]["Macro F1"]["interval"][0] -= (
        5e-5
    )
    regenerated["replications"]["Bi-LSTM"]["mean"] += 5e-5
    check_study(regenerated, canonical)


def test_rejects_drift_above_tolerance_in_other_metrics(canonical):
    regenerated = copy.deepcopy(canonical)
    regenerated["saved"]["Bi-LSTM"]["metrics"]["Macro F1"] += 2e-4
    with pytest.raises(ValueError, match="Macro F1"):
        check_study(regenerated, canonical)


@pytest.mark.parametrize("section", ["thresholds", "unknown_bins"])
def test_rejects_changed_decision_settings(canonical, section):
    regenerated = copy.deepcopy(canonical)
    model = regenerated["saved"]["Bi-LSTM"]
    if section == "thresholds":
        model[section][0] += 1e-7
    else:
        model[section][2]["above"] += 1e-7
    with pytest.raises(ValueError, match=section):
        check_study(regenerated, canonical)


def test_rejects_missing_metric(canonical):
    regenerated = copy.deepcopy(canonical)
    del regenerated["saved"]["Bi-LSTM"]["metrics"]["ROC-AUC"]
    with pytest.raises(ValueError, match="study keys differ"):
        check_study(regenerated, canonical)


def test_rejects_changed_replication_input(canonical):
    regenerated = copy.deepcopy(canonical)
    regenerated["replications"]["Bi-LSTM"]["runs"][0]["metrics"]["ROC-AUC"] += 1e-7
    with pytest.raises(ValueError, match="replications/Bi-LSTM/runs/0/metrics/ROC-AUC"):
        check_study(regenerated, canonical)


def test_accepts_unchanged_study(canonical):
    check_study(copy.deepcopy(canonical), canonical)


def test_accepts_float_array_drift():
    assert compare_numeric([[0.125, -0.12505]], [[0.125, -0.125]], "states") > 0


@pytest.mark.parametrize(
    "fresh", [[0.0], [[float("nan"), 0.0]], [[0.0002, 0.0]], [["0", "0"]]]
)
def test_rejects_invalid_float_arrays(fresh):
    with pytest.raises(ValueError, match="states"):
        compare_numeric(fresh, [[0.0, 0.0]], "states")
