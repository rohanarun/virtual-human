"""Longitudinal disease progression trajectories and renal/hepatic clearance staging."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def simulate_disease_progression(
    compound: Compound,
    base_ind: Individual,
    doses_per_stage: list[Dose],
    state: str,
    severities: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
) -> list[dict]:
    """Simulate exposure and target engagement across progressive disease severities."""
    if not severities:
        raise ValueError("severities must be non-empty")
    rows: list[dict] = []
    for sev in severities:
        s_clamped = float(np.clip(sev, 0.0, 1.0))
        d_ind = apply_disease_state(base_ind, state=state, severity=s_clamped)
        ov = disease_model_overrides(compound, d_ind, state=state, severity=s_clamped)
        model = PBPKModel(compound, d_ind, **ov)
        summary = summarize_pkpd(model, doses_per_stage, t_end_h=t_end_h, dt_h=dt_h)
        rows.append({
            "severity": s_clamped,
            "cardiac_output_l_h": float(d_ind.cardiac_output),
            "gfr_l_h": float(d_ind.gfr),
            **summary,
        })
    return rows


def rank_organ_drivers(
    compound: Compound,
    base_ind: Individual,
    doses: list[Dose],
    severity: float = 0.75,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
) -> dict[str, float]:
    """Compare relative AUC fold changes across single-organ disease states."""
    base_auc = max(
        summarize_pkpd(PBPKModel(compound, base_ind), doses, t_end_h=t_end_h, dt_h=dt_h)["auc_mg_h_l"],
        1e-18,
    )
    scores: dict[str, float] = {}
    for st in ("hepatic_impairment", "renal_impairment", "heart_failure"):
        d_ind = apply_disease_state(base_ind, state=st, severity=severity)
        ov = disease_model_overrides(compound, d_ind, state=st, severity=severity)
        s = summarize_pkpd(PBPKModel(compound, d_ind, **ov), doses, t_end_h=t_end_h, dt_h=dt_h)
        scores[st] = float(s["auc_mg_h_l"] / base_auc)
    return scores
