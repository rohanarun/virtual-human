"""Tests for tissue partition coefficient ranking and multi-organ exposure summaries."""

from vh.body import (
    MIDAZOLAM,
    THEOPHYLLINE,
    Dose,
    rank_tissue_partitioning,
    reference_individual,
    summarize_organ_exposure,
)


def test_rank_tissue_partitioning_sorted_descending():
    ind = reference_individual("male")
    ranked = rank_tissue_partitioning(MIDAZOLAM, ind)
    assert len(ranked) > 0
    vals = [v for _, v in ranked]
    assert vals == sorted(vals, reverse=True)


def test_summarize_organ_exposure_includes_key_organs():
    ind = reference_individual("female")
    exp = summarize_organ_exposure(
        THEOPHYLLINE,
        ind,
        [Dose(0.0, 200.0, "oral")],
        t_end_h=12.0,
        dt_h=0.2,
        disease_state="heart_failure",
        severity=0.6,
    )
    for org in ("plasma", "liver", "kidney", "brain", "heart", "lung", "adipose"):
        assert org in exp
        assert exp[org]["auc_mg_h_l"] >= 0.0
