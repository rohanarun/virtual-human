"""Clinical dose titration, accumulation alerts, and renal/hepatic adjustment rules."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .dosing import build_regimen, evaluate_regimen
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def titrate_regimen_to_window(
    compound: Compound,
    ind: Individual,
    interval_h: float = 12.0,
    n_doses: int = 4,
    route: str = "oral",
    target_auc_mg_h_l: float = 1.0,
    max_tolerable_cmax_mg_l: float = 0.5,
    t_end_h: float = 48.0,
    dt_h: float = 0.1,
    disease_state: str = "healthy",
    severity: float = 0.0,
) -> dict:
    """Scale a fixed-interval regimen to hit target AUC without exceeding Cmax ceiling."""
    if target_auc_mg_h_l <= 0.0 or max_tolerable_cmax_mg_l <= 0.0:
        raise ValueError("target_auc_mg_h_l and max_tolerable_cmax_mg_l must be positive")

    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    unit_reg = build_regimen(1.0, interval_h=interval_h, n_doses=n_doses, route=route)
    unit_model = PBPKModel(compound, subj, **ov)
    unit_sum = summarize_pkpd(unit_model, unit_reg, t_end_h=t_end_h, dt_h=dt_h)

    unit_auc = max(unit_sum["auc_mg_h_l"], 1e-18)
    unit_cmax = max(unit_sum["cmax_mg_l"], 1e-18)

    dose_for_auc = target_auc_mg_h_l / unit_auc
    max_safe_dose = max_tolerable_cmax_mg_l / unit_cmax
    chosen_dose = float(max(0.01, min(dose_for_auc, max_safe_dose)))

    reg = build_regimen(chosen_dose, interval_h=interval_h, n_doses=n_doses, route=route)
    ev = evaluate_regimen(
        compound,
        subj,
        reg,
        t_end_h=t_end_h,
        dt_h=dt_h,
        max_plasma_mg_l=max_tolerable_cmax_mg_l,
        overrides=ov,
    )
    return {
        "compound": compound.name,
        "disease_state": disease_state,
        "titrated_dose_mg": chosen_dose,
        "capped_by_safety": bool(max_safe_dose < dose_for_auc),
        "evaluation": ev,
    }


def evaluate_clinical_alerts(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    max_accumulation_ratio: float = 2.0,
    max_cmax_mg_l: float = 1.0,
    min_target_occupancy: float = 0.25,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    overrides: dict | None = None,
) -> dict:
    """Return structured clinical alerts for accumulation, Cmax ceiling, or under-exposure."""
    ev = evaluate_regimen(
        compound,
        ind,
        doses,
        t_end_h=t_end_h,
        dt_h=dt_h,
        min_target_occupancy=min_target_occupancy,
        max_plasma_mg_l=max_cmax_mg_l,
        overrides=overrides,
    )
    alerts: list[str] = []
    if not ev["within_safety_ceiling"]:
        alerts.append("cmax_exceeds_ceiling")
    if ev["accumulation_ratio"] > max_accumulation_ratio:
        alerts.append("excessive_accumulation")
    if "peak_occupancy" in ev and ev["peak_occupancy"] < min_target_occupancy:
        alerts.append("subtherapeutic_target_occupancy")

    return {
        "compound": compound.name,
        "individual": ind.label,
        "alerts": alerts,
        "has_alerts": len(alerts) > 0,
        "evaluation": ev,
    }
