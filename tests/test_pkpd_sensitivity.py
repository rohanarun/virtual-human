"""Tests for normalized local PK/PD parameter elasticities."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    local_parameter_sensitivity,
    reference_individual,
)


def test_local_parameter_sensitivity_signs_and_bounds():
    ind = reference_individual("male")
    sens_oral = local_parameter_sensitivity(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 7.5, "oral")],
        perturbation=0.05,
        t_end_h=12.0,
        dt_h=0.1,
    )
    assert set(sens_oral.keys()) == {"fu", "clint_scale", "peff_1e4_cm_s", "renal_filtration"}
    # Increasing intrinsic clearance scale reduces plasma exposure (negative elasticity)
    assert sens_oral["clint_scale"]["auc_elasticity"] < 0.0
    # Increasing gut permeability increases oral absorption (positive elasticity)
    assert sens_oral["peff_1e4_cm_s"]["auc_elasticity"] > 0.0

    sens_theo = local_parameter_sensitivity(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "iv")],
        perturbation=0.05,
        t_end_h=12.0,
        dt_h=0.1,
    )
    assert sens_theo["clint_scale"]["auc_elasticity"] < 0.0


def test_local_parameter_sensitivity_invalid_inputs():
    with pytest.raises(ValueError):
        local_parameter_sensitivity(MIDAZOLAM, reference_individual("male"), [Dose(0.0, 5.0, "iv")], perturbation=0.0)
    with pytest.raises(ValueError):
        local_parameter_sensitivity(MIDAZOLAM, reference_individual("male"), [Dose(0.0, 5.0, "iv")], parameters=("bad_param",))
