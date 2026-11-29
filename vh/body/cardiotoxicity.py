"""Cardiac exposure and QT/conduction risk screening helpers."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def assess_cardiac_risk(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    herg_ic50_nm: float = 1000.0,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    disease_state: str = "healthy",
    severity: float = 0.0,
) -> dict:
    """Estimate unbound myocardial exposure and hERG safety margin (`IC50 / Cmax_u,heart`)."""
    if herg_ic50_nm <= 0.0:
        raise ValueError("herg_ic50_nm must be positive")

    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    model = PBPKModel(compound, subj, **ov)
    sim = model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)

    heart_unbound_nm = (sim["heart"] * model.p.fu / model.p.kp["heart"]) / compound.mw * 1e6
    peak_unbound_nm = float(np.max(heart_unbound_nm))
    safety_margin = float(herg_ic50_nm / max(peak_unbound_nm, 1e-18))

    return {
        "compound": compound.name,
        "disease_state": disease_state,
        "peak_heart_unbound_nm": peak_unbound_nm,
        "herg_ic50_nm": float(herg_ic50_nm),
        "herg_safety_margin": safety_margin,
        "elevated_arrhythmia_risk": bool(safety_margin < 30.0),
    }
