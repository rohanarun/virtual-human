"""Tests for unified clinical PK/PD and multi-organ safety reporting."""

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    build_clinical_assessment,
    reference_individual,
)


def test_build_clinical_assessment_structure():
    ind = reference_individual("male")
    rep = build_clinical_assessment(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 7.5, "oral")],
        disease_state="hepatic_impairment",
        severity=0.6,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert rep["compound"] == "midazolam"
    assert isinstance(rep["any_risk_flag"], bool)
    for key in ("pkpd", "hepatic", "oral_bioavailability", "organ_risk", "cns", "cardiac"):
        assert key in rep and isinstance(rep[key], dict)


def test_build_clinical_assessment_theophylline_healthy():
    ind = reference_individual("female")
    rep = build_clinical_assessment(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert rep["compound"] == "theophylline"
    assert rep["pkpd"]["auc_mg_h_l"] > 0.0
