"""Tests for clinical compound library, DDI perpetrator matrices, and dose adjustment."""

import pytest

from vh.body import (
    CLINICAL_COMPOUNDS,
    MIDAZOLAM,
    THEOPHYLLINE,
    WARFARIN_S,
    Dose,
    evaluate_ddi_matrix,
    predict_disease_adjusted_dose,
    reference_individual,
)


def test_clinical_compounds_and_ddi_matrix():
    ind = reference_individual("male")
    assert set(CLINICAL_COMPOUNDS.keys()) == {"midazolam", "theophylline", "s_warfarin"}

    theo_ddi = evaluate_ddi_matrix(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        inhibitors={"strong_1a2": ("CYP1A2", 0.8), "moderate_1a2": ("CYP1A2", 0.4)},
        t_end_h=24.0,
        dt_h=0.1,
    )
    assert theo_ddi["baseline"]["auc_ratio"] == pytest.approx(1.0)
    assert theo_ddi["strong_1a2"]["auc_ratio"] > theo_ddi["moderate_1a2"]["auc_ratio"] > 1.0


def test_warfarin_and_midazolam_disease_dose_adjustment():
    ind = reference_individual("male")
    adj = predict_disease_adjusted_dose(
        WARFARIN_S,
        ind,
        reference_dose_mg=5.0,
        route="oral",
        state="hepatic_impairment",
        severity=0.75,
        t_end_h=24.0,
        dt_h=0.1,
    )
    assert adj["adjusted_dose_mg"] > 0.0
    assert adj["adjusted_disease_auc_mg_h_l"] == pytest.approx(adj["healthy_auc_mg_h_l"], rel=1e-6)

    mdz_adj = predict_disease_adjusted_dose(
        MIDAZOLAM,
        ind,
        reference_dose_mg=5.0,
        route="iv",
        state="renal_impairment",
        severity=0.6,
        t_end_h=24.0,
        dt_h=0.1,
    )
    assert mdz_adj["adjusted_dose_mg"] > 0.0
