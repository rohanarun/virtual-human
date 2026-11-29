"""Tests for patient exposure tier classification and cohort regimen triage."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    classify_exposure_tier,
    triage_cohort_regimen,
)


def test_classify_exposure_tier_boundaries():
    assert classify_exposure_tier(0.1, 0.2, target_auc_mg_h_l=0.5, max_tolerable_cmax_mg_l=1.0) == "subtherapeutic_risk"
    assert classify_exposure_tier(0.8, 0.4, target_auc_mg_h_l=0.5, max_tolerable_cmax_mg_l=1.0) == "within_target_window"
    assert classify_exposure_tier(0.8, 0.85, target_auc_mg_h_l=0.5, max_tolerable_cmax_mg_l=1.0) == "borderline_safety"
    assert classify_exposure_tier(2.0, 1.5, target_auc_mg_h_l=0.5, max_tolerable_cmax_mg_l=1.0) == "high_toxicity_risk"


def test_triage_cohort_regimen_sums_to_cohort_size():
    res = triage_cohort_regimen(
        MIDAZOLAM,
        [Dose(0.0, 5.0, "iv")],
        n_subjects=10,
        disease_state="renal_impairment",
        severity=0.6,
        seed=19,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert res["n_subjects"] == 10
    assert sum(res["tier_counts"].values()) == 10
    assert pytest.approx(sum(res["tier_fractions"].values()), rel=1e-12) == 1.0


def test_triage_cohort_regimen_theophylline_and_invalid_n():
    res = triage_cohort_regimen(
        THEOPHYLLINE,
        [Dose(0.0, 200.0, "oral")],
        n_subjects=8,
        seed=23,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert res["median_peak_occupancy"] is not None and 0.0 <= res["median_peak_occupancy"] <= 1.0
    with pytest.raises(ValueError):
        triage_cohort_regimen(MIDAZOLAM, [Dose(0.0, 5.0, "iv")], n_subjects=0)
