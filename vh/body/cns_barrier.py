"""Blood-brain barrier penetration and CNS target occupancy diagnostics."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def assess_cns_penetration(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    disease_state: str = "healthy",
    severity: float = 0.0,
) -> dict:
    """Compare unbound brain interstitial exposure against unbound plasma exposure (`Kp,uu,brain` proxy)."""
    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    model = PBPKModel(compound, subj, **ov)
    sim = model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)
    t = sim["time_h"]

    plasma_unbound_mg_l = sim["plasma"] * model.p.fu
    brain_unbound_mg_l = sim["brain_unbound"]
    auc_plasma_u = max(float(np.trapezoid(plasma_unbound_mg_l, t)), 1e-18)
    auc_brain_u = float(np.trapezoid(brain_unbound_mg_l, t))

    return {
        "compound": compound.name,
        "disease_state": disease_state,
        "kp_brain_total": float(model.p.kp["brain"]),
        "auc_brain_unbound_mg_h_l": auc_brain_u,
        "auc_plasma_unbound_mg_h_l": auc_plasma_u,
        "brain_to_plasma_unbound_auc_ratio": float(auc_brain_u / auc_plasma_u),
        "cmax_brain_unbound_nm": float(np.max(brain_unbound_mg_l) / compound.mw * 1e6),
    }
