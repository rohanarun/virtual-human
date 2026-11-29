"""Tests for longitudinal disease severity trajectories and organ driver ranking."""

import pytest

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    rank_organ_drivers,
    reference_individual,
    simulate_disease_progression,
)


def test_simulate_disease_progression_stages():
    ind = reference_individual("male")
    traj = simulate_disease_progression(
        MIDAZOLAM,
        ind,
        [Dose(0.0, 5.0, "iv")],
        state="heart_failure",
        severities=(0.0, 0.4, 0.8),
        t_end_h=12.0,
        dt_h=0.2,
    )
    assert len(traj) == 3
    assert traj[0]["cardiac_output_l_h"] > traj[1]["cardiac_output_l_h"] > traj[2]["cardiac_output_l_h"]
    assert traj[0]["gfr_l_h"] > traj[1]["gfr_l_h"] > traj[2]["gfr_l_h"]


def test_rank_organ_drivers_returns_positive_ratios():
    ind = reference_individual("female")
    drivers = rank_organ_drivers(THEOPHYLLINE, ind, [Dose(0.0, 200.0, "oral")], severity=0.75, t_end_h=12.0, dt_h=0.2)
    assert set(drivers.keys()) == {"hepatic_impairment", "renal_impairment", "heart_failure"}
    assert all(v > 0.0 for v in drivers.values())


def test_simulate_disease_progression_empty_severities():
    with pytest.raises(ValueError):
        simulate_disease_progression(MIDAZOLAM, reference_individual("male"), [Dose(0.0, 5.0, "iv")], "heart_failure", severities=())
