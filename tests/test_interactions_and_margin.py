"""Tests for polypharmacy DDI evaluation and therapeutic window margins."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    compute_therapeutic_margin,
    evaluate_polypharmacy_ddi,
    reference_individual,
)


def test_polypharmacy_ddi_with_disease_state():
    ind = reference_individual("male")
    res = evaluate_polypharmacy_ddi(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 7.5, "oral")],
        inhibitor_steps=[("CYP3A4", 0.7)],
        disease_state="renal_impairment",
        severity=0.5,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert res["auc_fold_change"] > 1.0
    assert len(res["inhibitors"]) == 1


def test_compute_therapeutic_margin_and_validation():
    ind = reference_individual("female")
    m = compute_therapeutic_margin(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        min_efficacious_auc=1.0,
        max_tolerable_cmax=100.0,
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert m["efficacy_ratio"] > 0.0
    assert m["safety_margin"] > 0.0
    assert isinstance(m["within_window"], bool)

    with pytest.raises(ValueError):
        compute_therapeutic_margin(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], min_efficacious_auc=-1.0, max_tolerable_cmax=10.0)
