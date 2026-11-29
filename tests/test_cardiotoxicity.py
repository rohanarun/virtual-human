"""Tests for myocardial unbound exposure and hERG safety margin assessment."""

import pytest

from vh.body import (
    MIDAZOLAM,
    Dose,
    assess_cardiac_risk,
    reference_individual,
)


def test_assess_cardiac_risk_margins_and_flags():
    ind = reference_individual("male")
    safe = assess_cardiac_risk(MIDAZOLAM, ind, [Dose(0.0, 2.0, "oral")], herg_ic50_nm=50000.0, t_end_h=12.0, dt_h=0.2)
    assert safe["herg_safety_margin"] > 30.0
    assert safe["elevated_arrhythmia_risk"] is False

    risky = assess_cardiac_risk(MIDAZOLAM, ind, [Dose(0.0, 50.0, "iv")], herg_ic50_nm=1.0, t_end_h=12.0, dt_h=0.2)
    assert risky["herg_safety_margin"] < 30.0
    assert risky["elevated_arrhythmia_risk"] is True


def test_assess_cardiac_risk_invalid_ic50():
    with pytest.raises(ValueError):
        assess_cardiac_risk(MIDAZOLAM, reference_individual("male"), [Dose(0.0, 5.0, "iv")], herg_ic50_nm=0.0)
