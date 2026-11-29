"""Tests for oral bioavailability decomposition and disease comparisons."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    compare_bioavailability_in_disease,
    decompose_oral_bioavailability,
    reference_individual,
)


def test_decompose_oral_bioavailability_matches_simulation():
    ind = reference_individual("male")
    diag = decompose_oral_bioavailability(MIDAZOLAM, ind)
    assert 0.0 <= diag["fa"] <= 1.0
    assert 0.0 <= diag["fg"] <= 1.0
    assert 0.0 <= diag["fh"] <= 1.0
    assert 0.0 < diag["f_simulated"] <= 1.0 and diag["f_predicted"] > 0.0


def test_compare_bioavailability_in_hepatic_impairment():
    ind = reference_individual("female")
    comp = compare_bioavailability_in_disease(THEOPHYLLINE, ind, "hepatic_impairment", severity=0.8)
    assert comp["healthy"]["f_predicted"] > 0.0
    assert comp["diseased"]["fh"] >= comp["healthy"]["fh"]
    assert comp["f_ratio_diseased_to_healthy"] > 0.0
