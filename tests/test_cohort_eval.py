"""Tests for virtual clinical cohort simulation and percentile summaries."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    simulate_cohort_outcomes,
)


def test_simulate_cohort_outcomes_healthy_and_diseased():
    res_h = simulate_cohort_outcomes(
        MIDAZOLAM,
        [Dose(0.0, 5.0, "iv")],
        n_subjects=12,
        disease_state="healthy",
        seed=3,
        t_end_h=12.0,
        dt_h=0.2,
        max_plasma_mg_l=5.0,
    )
    assert res_h["n_subjects"] == 12
    assert res_h["auc_p05_mg_h_l"] <= res_h["auc_median_mg_h_l"] <= res_h["auc_p95_mg_h_l"]
    assert 0.0 <= res_h["ceiling_exceedance_rate"] <= 1.0

    res_theo = simulate_cohort_outcomes(
        THEOPHYLLINE,
        [Dose(0.0, 200.0, "oral")],
        n_subjects=10,
        disease_state="heart_failure",
        severity=0.7,
        seed=5,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert res_theo["cmax_p95_mg_l"] >= res_theo["cmax_median_mg_l"]


def test_simulate_cohort_outcomes_invalid_n():
    with pytest.raises(ValueError):
        simulate_cohort_outcomes(MIDAZOLAM, [Dose(0.0, 5.0, "iv")], n_subjects=0)
