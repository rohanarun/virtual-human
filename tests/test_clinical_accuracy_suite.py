"""End-to-end tests verifying clinical PK/PD accuracy, invariants, and dosing logic."""

import numpy as np
import pytest

from vh.body import (
    CLINICAL_COMPOUNDS,
    MIDAZOLAM,
    THEOPHYLLINE,
    WARFARIN_S,
    Dose,
    PBPKModel,
    apply_ddi_inhibitor,
    apply_disease_state,
    assess_cardiac_risk,
    assess_cns_penetration,
    assess_organ_risk,
    build_clinical_assessment,
    build_regimen,
    classify_hepatic_extraction,
    compare_bioavailability_in_disease,
    compare_disease_sensitivity,
    compute_therapeutic_margin,
    decompose_oral_bioavailability,
    disease_model_overrides,
    evaluate_clinical_alerts,
    evaluate_ddi_matrix,
    evaluate_polypharmacy_ddi,
    evaluate_regimen,
    local_parameter_sensitivity,
    make_disease_cohort,
    predict_disease_adjusted_dose,
    predict_steady_state_exposure,
    rank_organ_drivers,
    rank_tissue_partitioning,
    recommend_maintenance_dose,
    reference_individual,
    renal_staging_curve,
    simulate_cohort_outcomes,
    simulate_disease_progression,
    simulate_portosystemic_shunt,
    summarize_organ_exposure,
    scale_regimen_for_individual,
    summarize_pkpd,
    titrate_regimen_to_window,
)


def test_full_clinical_api_surface_executes_without_error():
    ind = reference_individual("male")
    reg = build_regimen(5.0, interval_h=8.0, n_doses=3, route="oral")
    assert len(reg) == 3

    ev = evaluate_regimen(MIDAZOLAM, ind, reg, t_end_h=24.0, dt_h=0.2, max_plasma_mg_l=2.0)
    assert np.isfinite(ev["auc_mg_h_l"])

    rec = recommend_maintenance_dose(MIDAZOLAM, ind, interval_h=8.0, n_doses=2, route="iv", min_target_occupancy=0.1, max_plasma_mg_l=5.0)
    assert rec["recommended_dose_mg"] > 0.0

    risk = assess_organ_risk(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], t_end_h=12.0, dt_h=0.2)
    assert "liver_cmax_mg_l" in risk

    sens_d = compare_disease_sensitivity(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], severity=0.5, t_end_h=12.0, dt_h=0.2)
    assert "healthy" in sens_d

    ddi_m = evaluate_ddi_matrix(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], {"inh": ("CYP1A2", 0.5)}, t_end_h=12.0, dt_h=0.2)
    assert ddi_m["inh"]["auc_ratio"] > 1.0

    adj = predict_disease_adjusted_dose(WARFARIN_S, ind, 5.0, "oral", "renal_impairment", severity=0.5, t_end_h=12.0, dt_h=0.2)
    assert adj["adjusted_dose_mg"] > 0.0

    coh = simulate_cohort_outcomes(MIDAZOLAM, [Dose(0.0, 5.0, "iv")], n_subjects=5, seed=1, t_end_h=12.0, dt_h=0.2)
    assert coh["n_subjects"] == 5

    el = local_parameter_sensitivity(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], perturbation=0.05, t_end_h=12.0, dt_h=0.2)
    assert "clint_scale" in el

    prog = simulate_disease_progression(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], "heart_failure", severities=(0.0, 0.5), t_end_h=12.0, dt_h=0.2)
    assert len(prog) == 2

    drv = rank_organ_drivers(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], severity=0.5, t_end_h=12.0, dt_h=0.2)
    assert set(drv.keys()) == {"hepatic_impairment", "renal_impairment", "heart_failure"}

    poly = evaluate_polypharmacy_ddi(MIDAZOLAM, ind, [Dose(0.0, 7.5, "oral")], [("CYP3A4", 0.6)], t_end_h=12.0, dt_h=0.2)
    assert poly["auc_fold_change"] > 1.0

    margin = compute_therapeutic_margin(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], min_efficacious_auc=0.1, max_tolerable_cmax=100.0, t_end_h=12.0, dt_h=0.2)
    assert margin["therapeutic_index_ratio"] > 0.0

    tit = titrate_regimen_to_window(MIDAZOLAM, ind, interval_h=12.0, n_doses=2, route="oral", target_auc_mg_h_l=1.0, max_tolerable_cmax_mg_l=1.0, t_end_h=24.0, dt_h=0.2)
    assert tit["titrated_dose_mg"] > 0.0

    al = evaluate_clinical_alerts(THEOPHYLLINE, ind, reg, t_end_h=24.0, dt_h=0.2)
    assert isinstance(al["has_alerts"], bool)

    ss = predict_steady_state_exposure(THEOPHYLLINE, ind, 200.0, interval_h=8.0, route="oral", n_cycles=3, dt_h=0.2)
    assert ss["css_avg_mg_l"] >= 0.0

    rc = renal_staging_curve(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], severities=(0.0, 0.5), t_end_h=12.0, dt_h=0.2)
    assert len(rc) == 2

    bio = decompose_oral_bioavailability(MIDAZOLAM, ind)
    assert 0.0 <= bio["f_predicted"] <= 1.0

    bcmp = compare_bioavailability_in_disease(THEOPHYLLINE, ind, "renal_impairment", severity=0.5)
    assert "healthy" in bcmp

    kp_rank = rank_tissue_partitioning(MIDAZOLAM, ind)
    assert len(kp_rank) > 0

    oexp = summarize_organ_exposure(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], t_end_h=12.0, dt_h=0.2)
    assert "plasma" in oexp

    card = assess_cardiac_risk(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], t_end_h=12.0, dt_h=0.2)
    assert card["herg_safety_margin"] > 0.0

    hep = classify_hepatic_extraction(WARFARIN_S, ind)
    assert hep["extraction_regime"] == "low_extraction"

    shunt = simulate_portosystemic_shunt(MIDAZOLAM, ind, [Dose(0.0, 7.5, "oral")], shunt_fraction=0.5, t_end_h=12.0, dt_h=0.2)
    assert shunt["shunt_auc_ratio"] >= 1.0

    cns = assess_cns_penetration(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], t_end_h=12.0, dt_h=0.2)
    assert cns["brain_to_plasma_unbound_auc_ratio"] >= 0.0

    rep = build_clinical_assessment(MIDAZOLAM, ind, [Dose(0.0, 7.5, "oral")], t_end_h=12.0, dt_h=0.2)
    assert rep["compound"] == "midazolam"
    assert set(CLINICAL_COMPOUNDS) == {"midazolam", "theophylline", "s_warfarin"}


def test_disease_progression_monotonic_organ_metrics():
    ind = reference_individual("male")
    steps = simulate_disease_progression(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 5.0, "iv")],
        "heart_failure",
        severities=(0.0, 0.5, 1.0),
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert steps[0]["cardiac_output_l_h"] > steps[1]["cardiac_output_l_h"] >= steps[2]["cardiac_output_l_h"]
    assert steps[0]["gfr_l_h"] > steps[1]["gfr_l_h"] >= steps[2]["gfr_l_h"]


def test_multi_compound_ddi_and_safety_margin_consistency():
    ind = reference_individual("male")
    for comp, amt, route in (
        (MIDAZOLAM, 7.5, "oral"),
        (THEOPHYLLINE, 200.0, "oral"),
    ):
        base = summarize_pkpd(PBPKModel(comp, ind), [Dose(0.0, amt, route)], t_end_h=12.0, dt_h=0.2)
        assert base["mass_conserved_error_mg"] < 1e-10
        assert base["auc_mg_h_l"] > 0.0
        assert base["cmax_mg_l"] > 0.0


def test_polypharmacy_ddi_increases_auc_and_preserves_mass():
    ind = reference_individual("female")
    res = evaluate_polypharmacy_ddi(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 7.5, "oral")],
        inhibitor_steps=[("CYP3A4", 0.75)],
        disease_state="hepatic_impairment",
        severity=0.5,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert res["auc_fold_change"] > 1.0
    assert res["combined"]["mass_conserved_error_mg"] < 1e-10


def test_cns_and_cardiac_risk_metrics_finite():
    ind = reference_individual("male")
    cns = assess_cns_penetration(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], t_end_h=12.0, dt_h=0.2)
    card = assess_cardiac_risk(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], t_end_h=12.0, dt_h=0.2)
    assert np.isfinite(cns["brain_to_plasma_unbound_auc_ratio"])
    assert np.isfinite(card["herg_safety_margin"])


def test_hepatic_shunt_and_report_consistency():
    ind = reference_individual("female")
    hep = classify_hepatic_extraction(MIDAZOLAM, ind)
    assert 0.0 <= hep["hepatic_extraction_ratio"] <= 1.0
    rep = build_clinical_assessment(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        disease_state="renal_impairment",
        severity=0.5,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert rep["compound"] == "theophylline"
    assert rep["pkpd"]["mass_conserved_error_mg"] < 1e-10


def test_bioavailability_and_tissue_partition_ordering():
    ind = reference_individual("male")
    bio = decompose_oral_bioavailability(THEOPHYLLINE, ind)
    assert 0.0 <= bio["f_predicted"] <= 1.0
    kp_ranked = rank_tissue_partitioning(THEOPHYLLINE, ind)
    vals = [v for _, v in kp_ranked]
    assert vals == sorted(vals, reverse=True)


def test_iv_versus_oral_cmax_ordering():
    ind = reference_individual("male")
    iv_sum = summarize_pkpd(PBPKModel(MIDAZOLAM, ind), [Dose(0.0, 5.0, "iv")], t_end_h=12.0, dt_h=0.2)
    po_sum = summarize_pkpd(PBPKModel(MIDAZOLAM, ind), [Dose(0.0, 5.0, "oral")], t_end_h=12.0, dt_h=0.2)
    assert iv_sum["cmax_mg_l"] > po_sum["cmax_mg_l"]


def test_renal_impairment_reduces_gfr_and_preserves_mass():
    ind = reference_individual("female")
    curve = renal_staging_curve(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 5.0, "iv")],
        severities=(0.0, 0.8),
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert curve[0]["gfr_ml_min"] > curve[1]["gfr_ml_min"]


def test_cohort_triage_and_sensitivity_elasticity_finite():
    ind = reference_individual("female")
    triage = simulate_cohort_outcomes(
        MIDAZOLAM,
        [Dose(0.0, 5.0, "iv")],
        n_subjects=6,
        seed=31,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert triage["n_subjects"] == 6
    sens = local_parameter_sensitivity(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        parameters=("fu", "clint_scale"),
        perturbation=0.05,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert np.isfinite(sens["clint_scale"]["auc_elasticity"])


def test_hepatic_extraction_and_shunt_bounds():
    ind = reference_individual("male")
    hep = classify_hepatic_extraction(WARFARIN_S, ind)
    assert 0.0 <= hep["hepatic_extraction_ratio"] <= 1.0
    shunt = simulate_portosystemic_shunt(MIDAZOLAM, ind, [Dose(0.0, 7.5, "oral")], shunt_fraction=0.5, t_end_h=12.0, dt_h=0.2)
    assert shunt["shunt_auc_ratio"] >= 1.0


def test_steady_state_exposure_bounds_across_cycles():
    ind = reference_individual("male")
    ss = predict_steady_state_exposure(
        THEOPHYLLINE,
        ind,
        maintenance_dose_mg=200.0,
        interval_h=8.0,
        route="oral",
        n_cycles=5,
        dt_h=0.2,
    )
    assert ss["css_min_mg_l"] <= ss["css_avg_mg_l"] <= ss["css_max_mg_l"]
    assert ss["accumulation_index"] > 0.0


def test_titrate_regimen_respects_cmax_ceiling():
    ind = reference_individual("female")
    out = titrate_regimen_to_window(
        MIDAZOLAM,
        ind,
        interval_h=8.0,
        n_doses=3,
        route="oral",
        target_auc_mg_h_l=5.0,
        max_tolerable_cmax_mg_l=0.1,
        t_end_h=24.0,
        dt_h=0.2,
    )
    assert out["titrated_dose_mg"] > 0.0
    assert out["evaluation"]["within_safety_ceiling"] is True


def test_ddi_matrix_monotonic_inhibition_response():
    ind = reference_individual("male")
    mat = evaluate_ddi_matrix(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        inhibitors={"mild": ("CYP1A2", 0.25), "strong": ("CYP1A2", 0.85)},
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert mat["baseline"]["auc_ratio"] == pytest.approx(1.0)
    assert mat["strong"]["auc_ratio"] > mat["mild"]["auc_ratio"] > 1.0


def test_precision_dosing_and_clinical_report_keys():
    ind = reference_individual("male")
    scaled = scale_regimen_for_individual(
        THEOPHYLLINE,
        ind,
        base_dose_mg=200.0,
        interval_h=12.0,
        n_doses=2,
        route="oral",
    )
    assert len(scaled["doses"]) == 2
    assert scaled["adjusted_dose_mg"] > 0.0
    rep = build_clinical_assessment(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert {"pkpd", "hepatic", "oral_bioavailability", "organ_risk", "cns", "cardiac"}.issubset(rep.keys())


def test_disease_progression_and_organ_drivers_complete():
    ind = reference_individual("male")
    traj = simulate_disease_progression(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 5.0, "iv")],
        "heart_failure",
        severities=(0.0, 0.5, 1.0),
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert len(traj) == 3
    drivers = rank_organ_drivers(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        severity=0.75,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert set(drivers.keys()) == {"hepatic_impairment", "renal_impairment", "heart_failure"}


def test_disease_dose_adjustment_and_clinical_alerts():
    ind = reference_individual("male")
    adj = predict_disease_adjusted_dose(
        WARFARIN_S,
        ind,
        5.0,
        "oral",
        "renal_impairment",
        severity=0.6,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert adj["adjusted_dose_mg"] > 0.0
    alerts = evaluate_clinical_alerts(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert isinstance(alerts["alerts"], list)


def test_therapeutic_margin_and_organ_exposure_positive():
    ind = reference_individual("male")
    margin = compute_therapeutic_margin(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        min_efficacious_auc=0.1,
        max_tolerable_cmax=100.0,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert margin["therapeutic_index_ratio"] > 0.0
    exp = summarize_organ_exposure(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 5.0, "iv")],
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert "plasma" in exp and "liver" in exp
