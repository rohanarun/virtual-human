"""Tests for exact periodic steady-state PBPK solver."""

import numpy as np
import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    WARFARIN_S,
    Dose,
    PBPKModel,
    apply_disease_state,
    disease_model_overrides,
    exact_periodic_steady_state,
    exact_steady_state_parameter_sweep,
    solve_exact_steady_state_dose,
    reference_individual,
)


def test_exact_periodic_steady_state_is_periodic_invariant():
    ind = reference_individual("male")
    model = PBPKModel(THEOPHYLLINE, ind)
    ss = exact_periodic_steady_state(model, dose_mg=200.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss["css_min_mg_l"] <= ss["css_avg_mg_l"] <= ss["css_max_mg_l"]
    assert ss["auc_interval_mg_h_l"] > 0.0
    assert np.isfinite(ss["terminal_half_life_h"])


def test_exact_periodic_steady_state_iv_bolus_and_infusion():
    ind = reference_individual("female")
    m_bolus = PBPKModel(MIDAZOLAM, ind)
    ss_bolus = exact_periodic_steady_state(m_bolus, dose_mg=5.0, interval_h=6.0, route="iv", dt_h=0.1)
    ss_inf = exact_periodic_steady_state(m_bolus, dose_mg=5.0, interval_h=6.0, route="iv", infusion_duration_h=1.0, dt_h=0.1)
    assert ss_inf["css_max_mg_l"] <= ss_bolus["css_max_mg_l"]
    assert ss_inf["auc_interval_mg_h_l"] > 0.0


def test_exact_periodic_steady_state_validation():
    m = PBPKModel(WARFARIN_S, reference_individual("male"))
    with pytest.raises(ValueError):
        exact_periodic_steady_state(m, dose_mg=0.0, interval_h=24.0)
    with pytest.raises(ValueError):
        exact_periodic_steady_state(m, dose_mg=5.0, interval_h=0.0)
    with pytest.raises(ValueError):
        exact_periodic_steady_state(m, dose_mg=5.0, interval_h=24.0, route="sc")


def test_exact_steady_state_parameter_sweep_monotonic_clearance():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="iv", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_solve_exact_steady_state_dose_scales_linearly():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    d_low = solve_exact_steady_state_dose(m, interval_h=8.0, target_css_avg_mg_l=2.0, route="oral")
    d_high = solve_exact_steady_state_dose(m, interval_h=8.0, target_css_avg_mg_l=4.0, route="oral")
    assert d_high == pytest.approx(2.0 * d_low, rel=1e-12)


def test_solve_exact_steady_state_dose_roundtrips_target_css_avg():
    ind = reference_individual("female")
    m = PBPKModel(MIDAZOLAM, ind)
    target = 0.08
    dose = solve_exact_steady_state_dose(m, interval_h=6.0, target_css_avg_mg_l=target, route="oral")
    ss = exact_periodic_steady_state(m, dose_mg=dose, interval_h=6.0, route="oral", dt_h=0.05)
    assert ss["css_avg_mg_l"] == pytest.approx(target, rel=1e-2)


def test_solve_exact_steady_state_dose_invalid_target():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    with pytest.raises(ValueError):
        solve_exact_steady_state_dose(m, interval_h=8.0, target_css_avg_mg_l=0.0, route="oral")


def test_exact_periodic_steady_state_longer_interval_lowers_css_avg():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    ss_short = exact_periodic_steady_state(m, dose_mg=200.0, interval_h=6.0, route="oral", dt_h=0.1)
    ss_long = exact_periodic_steady_state(m, dose_mg=200.0, interval_h=12.0, route="oral", dt_h=0.1)
    assert ss_short["css_avg_mg_l"] > ss_long["css_avg_mg_l"]


def test_exact_periodic_steady_state_hepatic_impairment_increases_css_avg():
    ind = reference_individual("male")
    h_model = PBPKModel(MIDAZOLAM, ind)
    d_ind = apply_disease_state(ind, "hepatic_impairment", severity=0.8)
    ov = disease_model_overrides(MIDAZOLAM, d_ind, "hepatic_impairment", severity=0.8)
    d_model = PBPKModel(MIDAZOLAM, d_ind, **ov)
    ss_healthy = exact_periodic_steady_state(h_model, dose_mg=5.0, interval_h=8.0, route="oral", dt_h=0.1)
    ss_hepatic = exact_periodic_steady_state(d_model, dose_mg=5.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss_hepatic["css_avg_mg_l"] > ss_healthy["css_avg_mg_l"]


def test_exact_periodic_steady_state_renal_impairment_theophylline():
    ind = reference_individual("female")
    h_model = PBPKModel(THEOPHYLLINE, ind)
    d_ind = apply_disease_state(ind, "renal_impairment", severity=0.8)
    ov = disease_model_overrides(THEOPHYLLINE, d_ind, "renal_impairment", severity=0.8)
    d_model = PBPKModel(THEOPHYLLINE, d_ind, **ov)
    ss_healthy = exact_periodic_steady_state(h_model, dose_mg=200.0, interval_h=8.0, route="oral", dt_h=0.1)
    ss_renal = exact_periodic_steady_state(d_model, dose_mg=200.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss_renal["css_avg_mg_l"] >= ss_healthy["css_avg_mg_l"]


def test_exact_periodic_steady_state_heart_failure_positive_exposure():
    ind = reference_individual("male")
    d_ind = apply_disease_state(ind, "heart_failure", severity=0.8)
    ov = disease_model_overrides(MIDAZOLAM, d_ind, "heart_failure", severity=0.8)
    d_model = PBPKModel(MIDAZOLAM, d_ind, **ov)
    ss_hf = exact_periodic_steady_state(d_model, dose_mg=5.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss_hf["css_avg_mg_l"] > 0.0
    assert ss_hf["css_min_mg_l"] <= ss_hf["css_avg_mg_l"] <= ss_hf["css_max_mg_l"]


def test_exact_periodic_steady_state_warfarin_positive_exposure():
    ind = reference_individual("female")
    m = PBPKModel(WARFARIN_S, ind)
    ss = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=24.0, route="oral", dt_h=0.2)
    assert ss["css_avg_mg_l"] > 0.0
    assert ss["auc_interval_mg_h_l"] > 0.0


def test_exact_periodic_steady_state_accumulation_index_ge_one():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    ss = exact_periodic_steady_state(m, dose_mg=200.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss["accumulation_index"] >= 1.0


def test_exact_periodic_steady_state_scales_linearly_with_dose():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss1 = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=8.0, route="oral", dt_h=0.1)
    ss2 = exact_periodic_steady_state(m, dose_mg=10.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss2["css_avg_mg_l"] == pytest.approx(2.0 * ss1["css_avg_mg_l"], rel=1e-12)
    assert ss2["auc_interval_mg_h_l"] == pytest.approx(2.0 * ss1["auc_interval_mg_h_l"], rel=1e-12)


def test_exact_steady_state_parameter_sweep_fu_bounds():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="oral", scales=(0.5, 1.0, 1.5), parameter="fu")
    assert len(rows) == 3
    for row in rows:
        assert 1e-4 <= row["parameter_value"] <= 0.99
        assert row["css_avg_mg_l"] > 0.0


def test_exact_steady_state_parameter_sweep_peff_positive():
    ind = reference_individual("female")
    m = PBPKModel(MIDAZOLAM, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="oral", scales=(0.5, 1.0, 2.0), parameter="peff_1e4_cm_s")
    assert len(rows) == 3
    for row in rows:
        assert row["parameter_value"] > 0.0
        assert row["auc_interval_mg_h_l"] > 0.0


def test_exact_steady_state_parameter_sweep_validation():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    with pytest.raises(ValueError):
        exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, scales=(), parameter="clint_scale")
    with pytest.raises(ValueError):
        exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, scales=(1.0,), parameter="invalid_param")


def test_exact_periodic_steady_state_all_clinical_compounds():
    from vh.body import CLINICAL_COMPOUNDS
    ind = reference_individual("male")
    for name, comp in CLINICAL_COMPOUNDS.items():
        m = PBPKModel(comp, ind)
        ss = exact_periodic_steady_state(m, dose_mg=10.0, interval_h=8.0, route="oral", dt_h=0.2)
        assert ss["css_min_mg_l"] >= 0.0
        assert ss["css_avg_mg_l"] > 0.0
        assert ss["css_max_mg_l"] >= ss["css_avg_mg_l"]
        assert ss["auc_interval_mg_h_l"] > 0.0


def test_solve_exact_steady_state_dose_monotone_with_target():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    d_low = solve_exact_steady_state_dose(m, interval_h=8.0, target_css_avg_mg_l=1.5, route="oral")
    d_high = solve_exact_steady_state_dose(m, interval_h=8.0, target_css_avg_mg_l=3.0, route="oral")
    assert 0.0 < d_low < d_high


def test_solve_exact_steady_state_dose_iv_route():
    ind = reference_individual("female")
    m = PBPKModel(MIDAZOLAM, ind)
    dose = solve_exact_steady_state_dose(m, interval_h=6.0, target_css_avg_mg_l=0.05, route="iv")
    ss = exact_periodic_steady_state(m, dose_mg=dose, interval_h=6.0, route="iv", dt_h=0.05)
    assert dose > 0.0
    assert ss["css_avg_mg_l"] == pytest.approx(0.05, rel=1e-2)


def test_exact_steady_state_parameter_sweep_theophylline_clint():
    ind = reference_individual("female")
    m = PBPKModel(THEOPHYLLINE, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, route="oral", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_steady_state_parameter_sweep_warfarin_clint():
    ind = reference_individual("female")
    m = PBPKModel(WARFARIN_S, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=24.0, route="oral", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_solve_exact_steady_state_dose_increases_with_interval():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    d_q6 = solve_exact_steady_state_dose(m, interval_h=6.0, target_css_avg_mg_l=2.5, route="oral")
    d_q12 = solve_exact_steady_state_dose(m, interval_h=12.0, target_css_avg_mg_l=2.5, route="oral")
    assert 0.0 < d_q6 < d_q12


def test_solve_exact_steady_state_dose_infusion_roundtrip():
    ind = reference_individual("female")
    m = PBPKModel(MIDAZOLAM, ind)
    target = 0.04
    dose = solve_exact_steady_state_dose(
        m,
        interval_h=6.0,
        target_css_avg_mg_l=target,
        route="iv",
        infusion_duration_h=1.0,
    )
    ss = exact_periodic_steady_state(
        m,
        dose_mg=dose,
        interval_h=6.0,
        route="iv",
        infusion_duration_h=1.0,
        dt_h=0.05,
    )
    assert dose > 0.0
    assert ss["css_avg_mg_l"] == pytest.approx(target, rel=1e-2)


def test_exact_periodic_steady_state_peak_trough_fluctuation_increases_with_interval():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss_q6 = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="oral", dt_h=0.1)
    ss_q12 = exact_periodic_steady_state(m, dose_mg=10.0, interval_h=12.0, route="oral", dt_h=0.1)
    fluct_q6 = ss_q6["css_max_mg_l"] - max(ss_q6["css_min_mg_l"], 1e-12)
    fluct_q12 = ss_q12["css_max_mg_l"] - max(ss_q12["css_min_mg_l"], 1e-12)
    assert fluct_q12 > fluct_q6


def test_exact_periodic_steady_state_female_and_male_positive():
    for sex in ("female", "male"):
        ind = reference_individual(sex)
        m = PBPKModel(THEOPHYLLINE, ind)
        ss = exact_periodic_steady_state(m, dose_mg=200.0, interval_h=8.0, route="oral", dt_h=0.1)
        assert ss["css_avg_mg_l"] > 0.0
        assert ss["accumulation_index"] >= 1.0


def test_exact_steady_state_parameter_sweep_keys_and_scales():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    scales = (0.75, 1.0, 1.25)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="oral", scales=scales, parameter="clint_scale")
    assert [r["scale"] for r in rows] == list(scales)
    for r in rows:
        for key in ("scale", "parameter_value", "css_min_mg_l", "css_avg_mg_l", "css_max_mg_l", "auc_interval_mg_h_l"):
            assert key in r


def test_exact_periodic_steady_state_dt_refinement_consistency():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    ss_coarse = exact_periodic_steady_state(m, dose_mg=200.0, interval_h=8.0, route="oral", dt_h=0.2)
    ss_fine = exact_periodic_steady_state(m, dose_mg=200.0, interval_h=8.0, route="oral", dt_h=0.05)
    assert ss_fine["css_avg_mg_l"] == pytest.approx(ss_coarse["css_avg_mg_l"], rel=5e-2)
    assert ss_fine["auc_interval_mg_h_l"] == pytest.approx(ss_coarse["auc_interval_mg_h_l"], rel=5e-2)


def test_exact_periodic_steady_state_auc_matches_css_avg_times_interval():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    interval_h = 8.0
    ss = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=interval_h, route="oral", dt_h=0.1)
    assert ss["auc_interval_mg_h_l"] == pytest.approx(ss["css_avg_mg_l"] * interval_h, rel=1e-2)


def test_exact_steady_state_parameter_sweep_fu_decreases_css_avg():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="oral", scales=(0.5, 1.0, 1.5), parameter="fu")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_solve_exact_steady_state_dose_oral_roundtrip_theophylline():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    target = 2.0
    dose = solve_exact_steady_state_dose(m, interval_h=8.0, target_css_avg_mg_l=target, route="oral")
    ss = exact_periodic_steady_state(m, dose_mg=dose, interval_h=8.0, route="oral", dt_h=0.1)
    assert dose > 0.0
    assert ss["css_avg_mg_l"] == pytest.approx(target, rel=1e-2)


def test_exact_steady_state_parameter_sweep_default_scales_length():
    ind = reference_individual("female")
    m = PBPKModel(THEOPHYLLINE, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, route="oral")
    assert len(rows) == 5
    assert [r["scale"] for r in rows] == [0.5, 0.75, 1.0, 1.25, 1.5]


def test_exact_periodic_steady_state_accumulation_index_finite():
    ind = reference_individual("male")
    m = PBPKModel(WARFARIN_S, ind)
    ss = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=24.0, route="oral", dt_h=0.25)
    assert ss["accumulation_index"] == pytest.approx(ss["accumulation_index"], nan_ok=False)
    assert ss["accumulation_index"] >= 1.0


def test_solve_exact_steady_state_dose_warfarin_roundtrip():
    ind = reference_individual("female")
    m = PBPKModel(WARFARIN_S, ind)
    target = 1.5
    dose = solve_exact_steady_state_dose(m, interval_h=24.0, target_css_avg_mg_l=target, route="oral")
    ss = exact_periodic_steady_state(m, dose_mg=dose, interval_h=24.0, route="oral", dt_h=0.25)
    assert dose > 0.0
    assert ss["css_avg_mg_l"] == pytest.approx(target, rel=1e-2)


def test_exact_steady_state_parameter_sweep_peff_increases_css_avg():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="oral", scales=(0.25, 1.0, 2.0), parameter="peff_1e4_cm_s")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] <= rows[1]["css_avg_mg_l"] <= rows[2]["css_avg_mg_l"]


def test_solve_exact_steady_state_dose_infusion_increases_with_interval():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    d_q4 = solve_exact_steady_state_dose(
        m,
        interval_h=4.0,
        target_css_avg_mg_l=0.05,
        route="iv",
        infusion_duration_h=0.5,
    )
    d_q8 = solve_exact_steady_state_dose(
        m,
        interval_h=8.0,
        target_css_avg_mg_l=0.05,
        route="iv",
        infusion_duration_h=0.5,
    )
    assert 0.0 < d_q4 < d_q8


def test_exact_periodic_steady_state_min_avg_max_ordering():
    ind = reference_individual("male")
    m = PBPKModel(WARFARIN_S, ind)
    ss = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=24.0, route="oral", dt_h=0.25)
    assert ss["css_min_mg_l"] <= ss["css_avg_mg_l"] <= ss["css_max_mg_l"]


def test_exact_steady_state_parameter_sweep_peff_theophylline():
    ind = reference_individual("female")
    m = PBPKModel(THEOPHYLLINE, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, route="oral", scales=(0.5, 1.0, 1.5), parameter="peff_1e4_cm_s")
    assert len(rows) == 3
    for r in rows:
        assert r["parameter_value"] > 0.0
        assert r["css_avg_mg_l"] > 0.0


def test_exact_steady_state_parameter_sweep_fu_theophylline():
    ind = reference_individual("female")
    m = PBPKModel(THEOPHYLLINE, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, route="oral", scales=(0.5, 1.0, 1.5), parameter="fu")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_steady_state_parameter_sweep_fu_warfarin():
    ind = reference_individual("male")
    m = PBPKModel(WARFARIN_S, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=24.0, route="oral", scales=(0.5, 1.0, 1.5), parameter="fu")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_steady_state_parameter_sweep_peff_warfarin():
    ind = reference_individual("male")
    m = PBPKModel(WARFARIN_S, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=24.0, route="oral", scales=(0.5, 1.0, 1.5), parameter="peff_1e4_cm_s")
    assert len(rows) == 3
    for r in rows:
        assert r["parameter_value"] > 0.0
        assert r["css_avg_mg_l"] > 0.0


def test_exact_steady_state_parameter_sweep_midazolam_clint():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="oral", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_periodic_steady_state_infusion_css_max_lower_for_longer_infusion():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss_bolus = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="iv", infusion_duration_h=0.0, dt_h=0.05)
    ss_slow = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="iv", infusion_duration_h=2.0, dt_h=0.05)
    assert ss_slow["css_max_mg_l"] < ss_bolus["css_max_mg_l"]
    assert ss_slow["css_avg_mg_l"] > 0.0


def test_solve_exact_steady_state_dose_infusion_female_positive():
    ind = reference_individual("female")
    m = PBPKModel(MIDAZOLAM, ind)
    dose = solve_exact_steady_state_dose(
        m,
        interval_h=8.0,
        target_css_avg_mg_l=0.03,
        route="iv",
        infusion_duration_h=1.0,
    )
    ss = exact_periodic_steady_state(
        m,
        dose_mg=dose,
        interval_h=8.0,
        route="iv",
        infusion_duration_h=1.0,
        dt_h=0.05,
    )
    assert dose > 0.0
    assert ss["css_avg_mg_l"] > 0.0


def test_solve_exact_steady_state_dose_theophylline_iv_positive():
    ind = reference_individual("female")
    m = PBPKModel(THEOPHYLLINE, ind)
    dose = solve_exact_steady_state_dose(m, interval_h=8.0, target_css_avg_mg_l=1.8, route="iv")
    ss = exact_periodic_steady_state(m, dose_mg=dose, interval_h=8.0, route="iv", dt_h=0.1)
    assert dose > 0.0
    assert ss["css_avg_mg_l"] > 0.0


def test_solve_exact_steady_state_dose_warfarin_iv_positive():
    ind = reference_individual("male")
    m = PBPKModel(WARFARIN_S, ind)
    dose = solve_exact_steady_state_dose(m, interval_h=24.0, target_css_avg_mg_l=1.2, route="iv")
    ss = exact_periodic_steady_state(m, dose_mg=dose, interval_h=24.0, route="iv", dt_h=0.25)
    assert dose > 0.0
    assert ss["css_avg_mg_l"] > 0.0


def test_exact_periodic_steady_state_infusion_peak_lower_than_bolus():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss_bolus = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="iv", infusion_duration_h=0.0, dt_h=0.05)
    ss_inf = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="iv", infusion_duration_h=2.0, dt_h=0.05)
    assert ss_inf["css_max_mg_l"] < ss_bolus["css_max_mg_l"]
    assert ss_inf["css_avg_mg_l"] > 0.0


def test_exact_periodic_steady_state_oral_peak_lower_than_iv_bolus():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss_iv = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="iv", infusion_duration_h=0.0, dt_h=0.05)
    ss_po = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="oral", dt_h=0.05)
    assert ss_po["css_max_mg_l"] < ss_iv["css_max_mg_l"]
    assert ss_po["css_avg_mg_l"] > 0.0


def test_exact_periodic_steady_state_schedule_decreases_css_avg_with_interval():
    from vh.body.exact_pk import exact_periodic_steady_state_schedule
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    rows = exact_periodic_steady_state_schedule(m, dose_mg=200.0, intervals_h=(6.0, 12.0, 24.0), route="oral", dt_h=0.1)
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]
    assert [r["interval_h"] for r in rows] == [6.0, 12.0, 24.0]


def test_exact_periodic_steady_state_fluctuation_and_peak_trough_metrics():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss["fluctuation_index"] >= 0.0
    assert ss["peak_to_trough_ratio"] >= 1.0
    assert ss["fluctuation_index"] == pytest.approx(
        (ss["css_max_mg_l"] - ss["css_min_mg_l"]) / ss["css_avg_mg_l"],
        rel=1e-9,
    )


def test_exact_periodic_steady_state_swing_matches_peak_minus_trough():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss["swing_mg_l"] == pytest.approx(ss["css_max_mg_l"] - ss["css_min_mg_l"], rel=1e-12)


def test_exact_steady_state_spectral_analysis_contractive_and_cycles():
    from vh.body import exact_steady_state_spectral_analysis

    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    res = exact_steady_state_spectral_analysis(m, interval_h=6.0, route="oral")
    assert res["is_contractive"] is True
    assert 0.0 <= res["dominant_multiplier"] < 1.0
    assert 0.0 <= res["subdominant_multiplier"] <= res["dominant_multiplier"]
    assert res["cycles_to_99pct_steady_state"] >= 1
    assert res["asymptotic_accumulation_factor"] >= 1.0


def test_exact_steady_state_spectral_analysis_longer_interval_fewer_cycles():
    from vh.body import exact_steady_state_spectral_analysis

    ind = reference_individual("male")
    m = PBPKModel(WARFARIN_S, ind)
    q12 = exact_steady_state_spectral_analysis(m, interval_h=12.0, route="oral")
    q48 = exact_steady_state_spectral_analysis(m, interval_h=48.0, route="oral")
    assert q48["dominant_multiplier"] < q12["dominant_multiplier"]
    assert q48["cycles_to_99pct_steady_state"] <= q12["cycles_to_99pct_steady_state"]


def test_exact_steady_state_spectral_analysis_invalid_inputs():
    from vh.body import exact_steady_state_spectral_analysis

    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    with pytest.raises(ValueError):
        exact_steady_state_spectral_analysis(m, interval_h=0.0, route="oral")
    with pytest.raises(ValueError):
        exact_steady_state_spectral_analysis(m, interval_h=6.0, route="subcutaneous")


def test_exact_periodic_steady_state_oral_auc_le_iv_bolus():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss_iv = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="iv", infusion_duration_h=0.0, dt_h=0.05)
    ss_po = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="oral", dt_h=0.05)
    assert ss_po["auc_interval_mg_h_l"] > 0.0
    assert ss_po["auc_interval_mg_h_l"] <= ss_iv["auc_interval_mg_h_l"]


def test_exact_periodic_steady_state_auc_scales_linearly_with_dose():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    ss_1 = exact_periodic_steady_state(m, dose_mg=100.0, interval_h=8.0, route="oral", dt_h=0.1)
    ss_3 = exact_periodic_steady_state(m, dose_mg=300.0, interval_h=8.0, route="oral", dt_h=0.1)
    assert ss_3["auc_interval_mg_h_l"] == pytest.approx(3.0 * ss_1["auc_interval_mg_h_l"], rel=1e-9)


def test_exact_periodic_steady_state_css_min_scales_linearly_with_dose():
    ind = reference_individual("female")
    m = PBPKModel(WARFARIN_S, ind)
    ss_2 = exact_periodic_steady_state(m, dose_mg=2.0, interval_h=24.0, route="oral", dt_h=0.25)
    ss_6 = exact_periodic_steady_state(m, dose_mg=6.0, interval_h=24.0, route="oral", dt_h=0.25)
    assert ss_6["css_min_mg_l"] == pytest.approx(3.0 * ss_2["css_min_mg_l"], rel=1e-9)


def test_exact_periodic_steady_state_css_max_scales_linearly_with_dose():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss_2 = exact_periodic_steady_state(m, dose_mg=2.0, interval_h=6.0, route="oral", dt_h=0.05)
    ss_5 = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="oral", dt_h=0.05)
    assert ss_5["css_max_mg_l"] == pytest.approx(2.5 * ss_2["css_max_mg_l"], rel=1e-9)


def test_exact_periodic_steady_state_css_avg_scales_linearly_with_dose():
    ind = reference_individual("male")
    m = PBPKModel(MIDAZOLAM, ind)
    ss_2 = exact_periodic_steady_state(m, dose_mg=2.0, interval_h=6.0, route="oral", dt_h=0.05)
    ss_5 = exact_periodic_steady_state(m, dose_mg=5.0, interval_h=6.0, route="oral", dt_h=0.05)
    assert ss_5["css_avg_mg_l"] == pytest.approx(2.5 * ss_2["css_avg_mg_l"], rel=1e-9)


def test_exact_steady_state_parameter_sweep_clint_warfarin_decreases_exposure():
    ind = reference_individual("female")
    m = PBPKModel(WARFARIN_S, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=24.0, route="oral", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_steady_state_parameter_sweep_clint_theophylline_decreases_exposure():
    ind = reference_individual("female")
    m = PBPKModel(THEOPHYLLINE, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, route="oral", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_steady_state_parameter_sweep_clint_theophylline_iv():
    ind = reference_individual("male")
    m = PBPKModel(THEOPHYLLINE, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=200.0, interval_h=8.0, route="iv", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_steady_state_parameter_sweep_clint_warfarin_iv():
    ind = reference_individual("female")
    m = PBPKModel(WARFARIN_S, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=24.0, route="iv", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_exact_steady_state_parameter_sweep_clint_midazolam_iv():
    ind = reference_individual("female")
    m = PBPKModel(MIDAZOLAM, ind)
    rows = exact_steady_state_parameter_sweep(m, dose_mg=5.0, interval_h=6.0, route="iv", scales=(0.5, 1.0, 2.0), parameter="clint_scale")
    assert len(rows) == 3
    assert rows[0]["css_avg_mg_l"] > rows[1]["css_avg_mg_l"] > rows[2]["css_avg_mg_l"]


def test_predict_steady_state_clinical_state_hepatic_increases_midazolam_exposure():
    from vh.body.exact_pk import predict_steady_state_clinical_state
    ind = reference_individual("male")
    healthy_ss = predict_steady_state_clinical_state(
        MIDAZOLAM, ind, dose_mg=5.0, interval_h=8.0, route="oral", disease_state="healthy", severity=0.0, dt_h=0.1
    )
    cirr_ss = predict_steady_state_clinical_state(
        MIDAZOLAM, ind, dose_mg=5.0, interval_h=8.0, route="oral", disease_state="cirrhosis", severity=0.8, dt_h=0.1
    )
    assert cirr_ss["css_avg_mg_l"] > healthy_ss["css_avg_mg_l"]
    assert cirr_ss["auc_interval_mg_h_l"] > healthy_ss["auc_interval_mg_h_l"]


def test_predict_steady_state_ddi_increases_cyp3a4_substrate_auc():
    from vh.body.exact_pk import predict_steady_state_ddi
    ind = reference_individual("female")
    ddi_ss = predict_steady_state_ddi(
        MIDAZOLAM,
        ind,
        dose_mg=5.0,
        interval_h=8.0,
        enzyme="CYP3A4",
        inhibition_fraction=0.75,
        route="oral",
        dt_h=0.1,
    )
    assert ddi_ss["auc_fold_change"] > 1.0
    assert ddi_ss["css_avg_fold_change"] > 1.0
