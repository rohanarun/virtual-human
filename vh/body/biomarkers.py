"""Organ-level biomarker risk scoring and disease progression indicators."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def assess_organ_risk(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    t_end_h: float = 24.0,
    dt_h: float = 0.05,
    hepatotoxic_cmax_mg_l: float = 0.50,
    neuro_occ_threshold: float = 0.75,
    overrides: dict | None = None,
) -> dict:
    """Estimate organ-level exposure and risk indicators from simulated PK/PD."""
    if hepatotoxic_cmax_mg_l <= 0.0:
        raise ValueError("hepatotoxic_cmax_mg_l must be positive")
    if not (0.0 <= neuro_occ_threshold <= 1.0):
        raise ValueError("neuro_occ_threshold must be in [0, 1]")

    model = PBPKModel(compound, ind, **(overrides or {}))
    sim = model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)
    t = sim["time_h"]
    liver_cmax = float(np.max(sim["liver"]))
    liver_auc = float(np.trapezoid(sim["liver"], t))
    kidney_cmax = float(np.max(sim["kidney"]))

    liver_burden_index = liver_cmax / hepatotoxic_cmax_mg_l
    brain_unbound_nm = (sim["brain_unbound"] / compound.mw) * 1e6
    kd_nm = compound.target.kd_nm if compound.target is not None else 1.8
    brain_occ = brain_unbound_nm / (brain_unbound_nm + kd_nm)
    peak_brain_occ = float(np.max(brain_occ))

    risk_flags = []
    if liver_burden_index >= 1.0:
        risk_flags.append("elevated_hepatic_exposure")
    if peak_brain_occ >= neuro_occ_threshold:
        risk_flags.append("high_cns_receptor_occupancy")

    return {
        "compound": compound.name,
        "individual": ind.label,
        "liver_cmax_mg_l": liver_cmax,
        "liver_auc_mg_h_l": liver_auc,
        "kidney_cmax_mg_l": kidney_cmax,
        "liver_burden_index": float(liver_burden_index),
        "peak_brain_occupancy": peak_brain_occ,
        "high_risk": len(risk_flags) > 0,
        "risk_flags": risk_flags,
    }


def compare_disease_sensitivity(
    compound: Compound,
    base_ind: Individual,
    doses: list[Dose],
    states: tuple[str, ...] = ("healthy", "hepatic_impairment", "renal_impairment", "heart_failure"),
    severity: float = 0.75,
    t_end_h: float = 24.0,
    dt_h: float = 0.05,
) -> dict[str, dict]:
    """Compare PK/PD summary metrics across a baseline individual and clinical disease states."""
    healthy_pkpd = summarize_pkpd(PBPKModel(compound, base_ind), doses, t_end_h=t_end_h, dt_h=dt_h)
    healthy_auc = max(healthy_pkpd["auc_mg_h_l"], 1e-18)

    report: dict[str, dict] = {}
    for st in states:
        d_ind = apply_disease_state(base_ind, st, severity=severity)
        ov = disease_model_overrides(compound, d_ind, st, severity=severity)
        m = PBPKModel(compound, d_ind, **ov)
        pkpd = summarize_pkpd(m, doses, t_end_h=t_end_h, dt_h=dt_h)
        pkpd["auc_fold_vs_healthy"] = float(pkpd["auc_mg_h_l"] / healthy_auc)
        report[st] = pkpd
    return report
