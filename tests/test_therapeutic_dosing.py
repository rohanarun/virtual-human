"""Tests for multi-dose regimen construction, evaluation, and occupancy-guided dosing."""

import pytest

from vh.body import (
    MIDAZOLAM,
    apply_disease_state,
    build_regimen,
    disease_model_overrides,
    evaluate_regimen,
    recommend_maintenance_dose,
    reference_individual,
)


def test_regimen_evaluation_and_dose_adjustment_in_hepatic_impairment():
    ind_healthy = reference_individual("male")
    ind_cirr = apply_disease_state(ind_healthy, "hepatic_impairment", severity=0.8)
    ov_cirr = disease_model_overrides(MIDAZOLAM, ind_cirr, "hepatic_impairment", severity=0.8)

    reg = build_regimen(amount_mg=5.0, interval_h=8.0, n_doses=3, route="oral")
    assert len(reg) == 3

    ev_healthy = evaluate_regimen(MIDAZOLAM, ind_healthy, reg, t_end_h=24.0, dt_h=0.1, max_plasma_mg_l=0.2)
    ev_cirr = evaluate_regimen(MIDAZOLAM, ind_cirr, reg, t_end_h=24.0, dt_h=0.1, max_plasma_mg_l=0.2, overrides=ov_cirr)

    assert ev_cirr["cmax_mg_l"] != pytest.approx(ev_healthy["cmax_mg_l"], rel=0.05)
    assert "peak_occupancy" in ev_cirr and 0.0 <= ev_cirr["peak_occupancy"] <= 1.0


def test_recommend_maintenance_dose_respects_ceiling():
    ind = reference_individual("female")
    rec = recommend_maintenance_dose(
        MIDAZOLAM,
        ind,
        interval_h=6.0,
        n_doses=2,
        route="iv",
        min_target_occupancy=0.15,
        max_plasma_mg_l=1.5,
    )
    assert rec["recommended_dose_mg"] > 0.0
    assert rec["evaluation"]["within_safety_ceiling"] is True


def test_invalid_regimen_arguments():
    with pytest.raises(ValueError):
        build_regimen(amount_mg=0.0, interval_h=8.0, n_doses=2)
    with pytest.raises(ValueError):
        build_regimen(amount_mg=5.0, interval_h=8.0, n_doses=2, route="subcutaneous")
