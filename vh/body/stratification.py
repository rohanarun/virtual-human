"""Patient risk stratification and regimen triage across clinical cohorts."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .dosing import evaluate_regimen
from .pbpk import Dose, PBPKModel
from .physiology import Individual, sample_population


def classify_exposure_tier(
    auc_mg_h_l: float,
    cmax_mg_l: float,
    target_auc_mg_h_l: float = 0.5,
    max_tolerable_cmax_mg_l: float = 1.0,
) -> str:
    """Classify a single patient's simulated PK response into an actionable tier."""
    if target_auc_mg_h_l <= 0.0 or max_tolerable_cmax_mg_l <= 0.0:
        raise ValueError("target_auc_mg_h_l and max_tolerable_cmax_mg_l must be positive")
    if cmax_mg_l > max_tolerable_cmax_mg_l:
        return "high_toxicity_risk"
    if auc_mg_h_l < target_auc_mg_h_l:
        return "subtherapeutic_risk"
    if cmax_mg_l > 0.8 * max_tolerable_cmax_mg_l:
        return "borderline_safety"
    return "within_target_window"


def triage_cohort_regimen(
    compound: Compound,
    doses: list[Dose],
    n_subjects: int = 20,
    disease_state: str = "healthy",
    severity: float = 0.5,
    seed: int = 2026,
    target_auc_mg_h_l: float = 0.5,
    max_tolerable_cmax_mg_l: float = 1.0,
    min_target_occupancy: float = 0.20,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
) -> dict:
    """Stratify a sampled virtual cohort into exposure/safety tiers for a candidate regimen."""
    if n_subjects < 1:
        raise ValueError("n_subjects must be at least 1")

    pop = sample_population(n_subjects, seed=seed)
    tier_counts: dict[str, int] = {
        "within_target_window": 0,
        "borderline_safety": 0,
        "subtherapeutic_risk": 0,
        "high_toxicity_risk": 0,
    }
    occupancies: list[float] = []

    for ind in pop:
        subj = apply_disease_state(ind, state=disease_state, severity=severity)
        ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
        ev = evaluate_regimen(
            compound,
            subj,
            doses,
            t_end_h=t_end_h,
            dt_h=dt_h,
            min_target_occupancy=min_target_occupancy,
            max_plasma_mg_l=max_tolerable_cmax_mg_l,
            overrides=ov,
        )
        tier = classify_exposure_tier(
            auc_mg_h_l=ev["auc_mg_h_l"],
            cmax_mg_l=ev["cmax_mg_l"],
            target_auc_mg_h_l=target_auc_mg_h_l,
            max_tolerable_cmax_mg_l=max_tolerable_cmax_mg_l,
        )
        tier_counts[tier] += 1
        if "peak_occupancy" in ev:
            occupancies.append(float(ev["peak_occupancy"]))

    return {
        "compound": compound.name,
        "disease_state": disease_state,
        "n_subjects": int(n_subjects),
        "tier_counts": tier_counts,
        "tier_fractions": {k: float(v / n_subjects) for k, v in tier_counts.items()},
        "median_peak_occupancy": float(np.median(occupancies)) if occupancies else None,
    }
