"""Portosystemic shunting, hepatic extraction classification, and metabolic saturation checks."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def classify_hepatic_extraction(compound: Compound, ind: Individual, overrides: dict | None = None) -> dict:
    """Compute hepatic blood extraction ratio (`Eh`) and classify low/intermediate/high extraction."""
    model = PBPKModel(compound, ind, **(overrides or {}))
    p = model.p
    q_h = max(ind.liver_flow_total, 1e-12)
    fub = p.fu / max(p.bp, 1e-12)
    eh = float(np.clip((fub * p.clint_hep_l_h) / (q_h + fub * p.clint_hep_l_h), 0.0, 1.0))

    if eh < 0.30:
        regime = "low_extraction"
    elif eh <= 0.70:
        regime = "intermediate_extraction"
    else:
        regime = "high_extraction"

    return {
        "compound": compound.name,
        "hepatic_extraction_ratio": eh,
        "extraction_regime": regime,
        "liver_blood_flow_l_h": float(q_h),
        "hepatic_blood_clearance_l_h": float(p.cl_hep_blood_l_h),
    }


def simulate_portosystemic_shunt(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    shunt_fraction: float = 0.5,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    disease_state: str = "cirrhosis",
    severity: float = 0.7,
) -> dict:
    """Model portosystemic shunting by scaling effective hepatic first-pass extraction."""
    if not (0.0 <= shunt_fraction <= 1.0):
        raise ValueError("shunt_fraction must be in [0, 1]")

    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    base_model = PBPKModel(compound, subj, **ov)
    shunted_clint_scale = float(ov.get("clint_scale", 1.0)) * (1.0 - 0.5 * shunt_fraction)
    shunt_ov = {**ov, "clint_scale": max(0.01, shunted_clint_scale)}
    shunt_model = PBPKModel(compound, subj, **shunt_ov)

    sim_base = base_model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)
    sim_shunt = shunt_model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)
    t = sim_base["time_h"]
    auc_base = max(float(np.trapezoid(sim_base["plasma"], t)), 1e-18)
    auc_shunt = float(np.trapezoid(sim_shunt["plasma"], t))

    return {
        "compound": compound.name,
        "shunt_fraction": float(shunt_fraction),
        "auc_without_shunt": auc_base,
        "auc_with_shunt": auc_shunt,
        "shunt_auc_ratio": float(auc_shunt / auc_base),
    }
