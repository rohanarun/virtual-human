"""Tests for hepatic extraction classification and portosystemic shunt modeling."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    WARFARIN_S,
    Dose,
    classify_hepatic_extraction,
    reference_individual,
    simulate_portosystemic_shunt,
)


def test_classify_hepatic_extraction_regimes():
    ind = reference_individual("male")
    war = classify_hepatic_extraction(WARFARIN_S, ind)
    assert war["extraction_regime"] == "low_extraction"

    theo = classify_hepatic_extraction(THEOPHYLLINE, ind)
    assert theo["extraction_regime"] in ("low_extraction", "intermediate_extraction", "high_extraction")
    assert 0.0 <= theo["hepatic_extraction_ratio"] <= 1.0


def test_simulate_portosystemic_shunt_and_validation():
    ind = reference_individual("female")
    res = simulate_portosystemic_shunt(MIDAZOLAM, ind, [Dose(0.0, 7.5, "oral")], shunt_fraction=0.6, t_end_h=12.0, dt_h=0.2)
    assert res["shunt_auc_ratio"] > 1.0
    assert res["auc_with_shunt"] > res["auc_without_shunt"]

    with pytest.raises(ValueError):
        simulate_portosystemic_shunt(MIDAZOLAM, ind, [Dose(0.0, 7.5, "oral")], shunt_fraction=1.5)
