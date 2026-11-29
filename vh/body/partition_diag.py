"""Tissue partition diagnostics and organ distribution burden helpers."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def rank_tissue_partitioning(
    compound: Compound,
    ind: Individual,
    overrides: dict | None = None,
) -> list[tuple[str, float]]:
    """Return tissues sorted descending by Kp (tissue-to-plasma partition coefficient)."""
    model = PBPKModel(compound, ind, **(overrides or {}))
    return sorted(
        ((str(t), float(val)) for t, val in model.p.kp.items()),
        key=lambda item: item[1],
        reverse=True,
    )


def summarize_organ_exposure(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    disease_state: str = "healthy",
    severity: float = 0.0,
) -> dict[str, dict[str, float]]:
    """Compute peak concentration and AUC across major organs in healthy or disease state."""
    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    model = PBPKModel(compound, subj, **ov)
    sim = model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)
    t = sim["time_h"]

    organs = ("plasma", "liver", "kidney", "brain", "heart", "lung", "adipose")
    out: dict[str, dict[str, float]] = {}
    for org in organs:
        series = sim[org]
        out[org] = {
            "cmax_mg_l": float(np.max(series)),
            "auc_mg_h_l": float(np.trapezoid(series, t)),
        }
    return out
