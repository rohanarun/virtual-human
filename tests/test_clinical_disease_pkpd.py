"""Tests for clinical disease states, DDI inhibition, and PK/PD summaries."""

import numpy as np
import pytest

from vh.body import (
    MIDAZOLAM,
    Dose,
    PBPKModel,
    apply_ddi_inhibitor,
    apply_disease_state,
    disease_model_overrides,
    make_disease_cohort,
    reference_individual,
    summarize_pkpd,
)


def test_hepatic_impairment_reduces_clearance_and_increases_half_life():
    healthy_ind = reference_individual("male")
    cirr_ind = apply_disease_state(healthy_ind, "hepatic_impairment", severity=0.8)
    cirr_ov = disease_model_overrides(MIDAZOLAM, cirr_ind, "hepatic_impairment", severity=0.8)

    m_healthy = PBPKModel(MIDAZOLAM, healthy_ind)
    m_cirr = PBPKModel(MIDAZOLAM, cirr_ind, **cirr_ov)

    doses = [Dose(0.0, 5.0, "iv")]
    s_healthy = summarize_pkpd(m_healthy, doses, t_end_h=24.0, dt_h=0.1, ec50_nm=2.0)
    s_cirr = summarize_pkpd(m_cirr, doses, t_end_h=24.0, dt_h=0.1, ec50_nm=2.0)

    assert s_cirr["cl_total_plasma_l_h"] < s_healthy["cl_total_plasma_l_h"]
    assert s_cirr["terminal_half_life_h"] > s_healthy["terminal_half_life_h"]
    assert 0.0 <= s_cirr["pd_max_effect"] <= 1.0
    assert s_cirr["mass_conserved_error_mg"] < 1e-10


def test_heart_failure_reduces_cardiac_output_and_alters_pk():
    base = reference_individual("female")
    hf = apply_disease_state(base, "heart_failure", severity=0.7)
    assert hf.cardiac_output < base.cardiac_output
    assert hf.gfr < base.gfr
    assert hf.flows["lung"] == pytest.approx(hf.cardiac_output, rel=1e-12)
    assert sum(hf.flows[t] for t in ("heart", "brain", "muscle", "adipose", "skin", "bone", "kidney", "liver", "gut", "spleen", "pancreas", "rest")) == pytest.approx(hf.cardiac_output, rel=1e-12)

    m_base = PBPKModel(MIDAZOLAM, base)
    m_hf = PBPKModel(MIDAZOLAM, hf)
    s_base = summarize_pkpd(m_base, [Dose(0.0, 5.0, "iv")], t_end_h=24.0, dt_h=0.1)
    s_hf = summarize_pkpd(m_hf, [Dose(0.0, 5.0, "iv")], t_end_h=24.0, dt_h=0.1)
    assert s_hf["terminal_half_life_h"] != pytest.approx(s_base["terminal_half_life_h"], rel=0.05)
    assert s_hf["mass_conserved_error_mg"] < 1e-10


def test_renal_impairment_reduces_gfr():
    base = reference_individual("male")
    ckd = apply_disease_state(base, "renal_impairment", severity=0.9)
    assert ckd.gfr < 0.2 * base.gfr


def test_ddi_cyp3a4_inhibition_raises_oral_exposure():
    base = reference_individual("male")
    inhibited = apply_ddi_inhibitor(base, "CYP3A4", inhibition_fraction=0.85)
    m_base = PBPKModel(MIDAZOLAM, base)
    m_inh = PBPKModel(MIDAZOLAM, inhibited)
    s_base = summarize_pkpd(m_base, [Dose(0.0, 7.5, "oral")], t_end_h=24.0, dt_h=0.1)
    s_inh = summarize_pkpd(m_inh, [Dose(0.0, 7.5, "oral")], t_end_h=24.0, dt_h=0.1)
    assert s_inh["auc_mg_h_l"] > 2.0 * s_base["auc_mg_h_l"]
    assert s_inh["cl_total_plasma_l_h"] < s_base["cl_total_plasma_l_h"]


def test_disease_cohort_and_invalid_inputs():
    cohort = make_disease_cohort(8, "hepatic_impairment", severity=0.6, seed=7)
    assert len(cohort) == 8
    for ind, sev in cohort:
        assert 0.05 <= sev <= 1.0
        ov = disease_model_overrides(MIDAZOLAM, ind, "hepatic_impairment", severity=sev)
        m = PBPKModel(MIDAZOLAM, ind, **ov)
        res = summarize_pkpd(m, [Dose(0.0, 5.0, "oral")], t_end_h=12.0, dt_h=0.2)
        assert np.isfinite(res["auc_mg_h_l"]) and res["auc_mg_h_l"] > 0.0

    with pytest.raises(ValueError):
        apply_disease_state(reference_individual("male"), "unknown_disease")
    with pytest.raises(ValueError):
        apply_ddi_inhibitor(reference_individual("male"), "CYP3A4", 1.2)
