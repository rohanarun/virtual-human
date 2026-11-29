"""Tests for multi-cycle steady-state exposure and renal impairment curves."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    predict_steady_state_exposure,
    reference_individual,
    renal_staging_curve,
)


def test_predict_steady_state_exposure_metrics():
    ind = reference_individual("male")
    ss = predict_steady_state_exposure(
        THEOPHYLLINE,
        ind,
        maintenance_dose_mg=200.0,
        interval_h=8.0,
        route="oral",
        n_cycles=6,
        dt_h=0.2,
    )
    assert ss["css_min_mg_l"] <= ss["css_avg_mg_l"] <= ss["css_max_mg_l"]
    assert ss["accumulation_index"] >= 0.5


def test_renal_staging_curve_monotone_gfr():
    ind = reference_individual("female")
    curve = renal_staging_curve(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 5.0, "iv")],
        severities=(0.0, 0.5, 0.9),
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert len(curve) == 3
    assert curve[0]["gfr_ml_min"] > curve[1]["gfr_ml_min"] > curve[2]["gfr_ml_min"]
    assert curve[0]["cl_renal_l_h"] > curve[2]["cl_renal_l_h"]
