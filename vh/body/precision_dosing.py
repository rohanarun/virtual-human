"""Covariate-adjusted initial dosing and individual renal/hepatic dose multipliers."""
from __future__ import annotations
import numpy as np
from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual, reference_individual

def compute_covariate_dose_multiplier(compound: Compound, ind: Individual, route: str = "oral", disease_state: str = "healthy", severity: float = 0.0, ref_sex: str = "male", t_end_h: float = 24.0, dt_h: float = 0.1) -> dict:
    if route not in ("iv", "oral"):
        raise ValueError(f"Unsupported route {route!r}; expected 'iv' or 'oral'")
    ref_ind = reference_individual(ref_sex)
    ref_sum = summarize_pkpd(PBPKModel(compound, ref_ind), [Dose(0.0, 1.0, route)], t_end_h=t_end_h, dt_h=dt_h)
    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    subj_sum = summarize_pkpd(PBPKModel(compound, subj, **ov), [Dose(0.0, 1.0, route)], t_end_h=t_end_h, dt_h=dt_h)
    ref_auc = max(ref_sum["auc_mg_h_l"], 1e-18)
    subj_auc = max(subj_sum["auc_mg_h_l"], 1e-18)
    mult = float(ref_auc / subj_auc)
    return {"compound": compound.name, "individual": subj.label, "route": route, "disease_state": disease_state, "dose_multiplier": mult, "predicted_auc_ratio_at_1mg": float(subj_auc / ref_auc)}

def scale_regimen_for_individual(compound: Compound, ind: Individual, base_dose_mg: float, interval_h: float, n_doses: int, route: str = "oral", disease_state: str = "healthy", severity: float = 0.0) -> dict:
    if base_dose_mg <= 0.0:
        raise ValueError("base_dose_mg must be positive")
    cov = compute_covariate_dose_multiplier(compound=compound, ind=ind, route=route, disease_state=disease_state, severity=severity)
    adj_dose_mg = float(base_dose_mg * cov["dose_multiplier"])
    doses = [Dose(time_h=k * float(interval_h), amount_mg=adj_dose_mg, route=route) for k in range(int(n_doses))]
    return {"base_dose_mg": float(base_dose_mg), "adjusted_dose_mg": adj_dose_mg, "dose_multiplier": cov["dose_multiplier"], "n_doses": int(n_doses), "interval_h": float(interval_h), "doses": doses}
