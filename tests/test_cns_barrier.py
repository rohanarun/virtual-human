"""Tests for blood-brain barrier unbound exposure ratios."""

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    assess_cns_penetration,
    reference_individual,
)


def test_assess_cns_penetration_positive_ratios():
    ind = reference_individual("male")
    res = assess_cns_penetration(MIDAZOLAM, ind, [Dose(0.0, 5.0, "iv")], t_end_h=12.0, dt_h=0.2)
    assert res["brain_to_plasma_unbound_auc_ratio"] > 0.0
    assert res["cmax_brain_unbound_nm"] > 0.0

    theo = assess_cns_penetration(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], t_end_h=12.0, dt_h=0.2)
    assert theo["brain_to_plasma_unbound_auc_ratio"] >= 0.0
