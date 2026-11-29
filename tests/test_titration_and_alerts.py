"""Tests for regimen titration and clinical safety/efficacy alerts."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    build_regimen,
    evaluate_clinical_alerts,
    reference_individual,
    titrate_regimen_to_window,
)


def test_titrate_regimen_to_window_respects_cmax():
    ind = reference_individual("male")
    out = titrate_regimen_to_window(
        MIDAZOLAM,
        ind,
        interval_h=8.0,
        n_doses=3,
        route="oral",
        target_auc_mg_h_l=5.0,
        max_tolerable_cmax_mg_l=0.1,
        t_end_h=24.0,
        dt_h=0.1,
    )
    assert out["titrated_dose_mg"] > 0.0
    assert out["evaluation"]["within_safety_ceiling"] is True


def test_evaluate_clinical_alerts_detects_subtherapeutic_and_high_dose():
    ind = reference_individual("female")
    reg_low = build_regimen(0.01, interval_h=12.0, n_doses=2, route="oral")
    low_alerts = evaluate_clinical_alerts(
        MIDAZOLAM,
        ind,
        reg_low,
        max_cmax_mg_l=10.0,
        min_target_occupancy=0.95,
        t_end_h=24.0,
        dt_h=0.1,
    )
    assert "subtherapeutic_target_occupancy" in low_alerts["alerts"]
    assert low_alerts["has_alerts"] is True

    reg_high = build_regimen(500.0, interval_h=6.0, n_doses=4, route="iv")
    high_alerts = evaluate_clinical_alerts(THEOPHYLLINE, ind, reg_high, max_cmax_mg_l=0.1, t_end_h=24.0, dt_h=0.1)
    assert "cmax_exceeds_ceiling" in high_alerts["alerts"]
