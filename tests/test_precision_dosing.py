"""Tests for covariate-based dose multipliers and individual regimen scaling."""
import pytest
from vh.body import MIDAZOLAM, THEOPHYLLINE, compute_covariate_dose_multiplier, make_individual, reference_individual, scale_regimen_for_individual

def test_covariate_dose_multiplier_and_scaling():
    ind = make_individual("female", age=65.0, body_mass=58.0, height=162.0)
    cov = compute_covariate_dose_multiplier(THEOPHYLLINE, ind, route="oral", disease_state="hepatic_impairment", severity=0.7, t_end_h=12.0, dt_h=0.2)
    assert cov["dose_multiplier"] > 0.0
    scaled = scale_regimen_for_individual(THEOPHYLLINE, ind, base_dose_mg=200.0, interval_h=12.0, n_doses=2, route="oral", disease_state="hepatic_impairment", severity=0.7)
    assert len(scaled["doses"]) == 2
    assert scaled["adjusted_dose_mg"] > 0.0 and scaled["dose_multiplier"] > 0.0

def test_precision_dosing_validation():
    ind = reference_individual("male")
    with pytest.raises(ValueError):
        compute_covariate_dose_multiplier(MIDAZOLAM, ind, route="im")
    with pytest.raises(ValueError):
        scale_regimen_for_individual(MIDAZOLAM, ind, base_dose_mg=0.0, interval_h=8.0, n_doses=2)
