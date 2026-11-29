"""Multi-agent polypharmacy DDI evaluation and therapeutic index margin helpers."""

from __future__ import annotations

import numpy as np

from .clinical import apply_ddi_inhibitor, apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def evaluate_polypharmacy_ddi(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    inhibitor_steps: list[tuple[str, float]],
    disease_state: str = "healthy",
    severity: float = 0.0,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
) -> dict:
    """Apply sequential enzyme inhibitions on top of an optional disease state."""
    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    base_summary = summarize_pkpd(PBPKModel(compound, subj, **ov), doses, t_end_h=t_end_h, dt_h=dt_h)

    cur_ind = subj
    applied = []
    for enzyme, frac in inhibitor_steps:
        cur_ind = apply_ddi_inhibitor(cur_ind, enzyme=enzyme, inhibition_fraction=frac)
        applied.append({"enzyme": enzyme, "inhibition_fraction": float(frac)})

    combo_summary = summarize_pkpd(PBPKModel(compound, cur_ind, **ov), doses, t_end_h=t_end_h, dt_h=dt_h)
    base_auc = max(base_summary["auc_mg_h_l"], 1e-18)
    base_cmax = max(base_summary["cmax_mg_l"], 1e-18)

    return {
        "compound": compound.name,
        "disease_state": disease_state,
        "inhibitors": applied,
        "baseline": base_summary,
        "combined": combo_summary,
        "auc_fold_change": float(combo_summary["auc_mg_h_l"] / base_auc),
        "cmax_fold_change": float(combo_summary["cmax_mg_l"] / base_cmax),
    }


def compute_therapeutic_margin(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    min_efficacious_auc: float,
    max_tolerable_cmax: float,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    overrides: dict | None = None,
) -> dict:
    """Compute exposure-efficacy ratio and safety-ceiling margin for a candidate regimen."""
    if min_efficacious_auc <= 0.0 or max_tolerable_cmax <= 0.0:
        raise ValueError("min_efficacious_auc and max_tolerable_cmax must be positive")
    s = summarize_pkpd(PBPKModel(compound, ind, **(overrides or {})), doses, t_end_h=t_end_h, dt_h=dt_h)
    efficacy_ratio = float(s["auc_mg_h_l"] / min_efficacious_auc)
    safety_margin = float(max_tolerable_cmax / max(s["cmax_mg_l"], 1e-18))
    return {
        "compound": compound.name,
        "auc_mg_h_l": s["auc_mg_h_l"],
        "cmax_mg_l": s["cmax_mg_l"],
        "efficacy_ratio": efficacy_ratio,
        "safety_margin": safety_margin,
        "therapeutic_index_ratio": float(efficacy_ratio * safety_margin),
        "within_window": bool(efficacy_ratio >= 1.0 and safety_margin >= 1.0),
    }
