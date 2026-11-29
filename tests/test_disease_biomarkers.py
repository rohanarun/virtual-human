"""Tests for organ-level biomarker risk scoring and disease sensitivity comparisons."""

import pytest

from vh.body import (
    MIDAZOLAM,
    Dose,
    assess_organ_risk,
    compare_disease_sensitivity,
    reference_individual,
)


def test_assess_organ_risk_and_flags():
    ind = reference_individual("male")
    low_risk = assess_organ_risk(MIDAZOLAM, ind, [Dose(0.0, 2.0, "oral")], hepatotoxic_cmax_mg_l=10.0, neuro_occ_threshold=0.99)
    assert low_risk["high_risk"] is False
    assert low_risk["risk_flags"] == []

    high_risk = assess_organ_risk(MIDAZOLAM, ind, [Dose(0.0, 50.0, "iv")], hepatotoxic_cmax_mg_l=0.01, neuro_occ_threshold=0.01)
    assert high_risk["high_risk"] is True
    assert "elevated_hepatic_exposure" in high_risk["risk_flags"]
    assert "high_cns_receptor_occupancy" in high_risk["risk_flags"]


def test_compare_disease_sensitivity_across_states():
    ind = reference_individual("female")
    rep = compare_disease_sensitivity(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 7.5, "oral")],
        states=("healthy", "hepatic_impairment", "renal_impairment", "heart_failure"),
        severity=0.75,
        t_end_h=12.0,
        dt_h=0.1,
    )
    assert set(rep.keys()) == {"healthy", "hepatic_impairment", "renal_impairment", "heart_failure"}
    assert rep["healthy"]["auc_fold_vs_healthy"] == pytest.approx(1.0, rel=1e-12)
    assert rep["hepatic_impairment"]["cl_total_plasma_l_h"] < rep["healthy"]["cl_total_plasma_l_h"]
