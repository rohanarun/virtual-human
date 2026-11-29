"""Oral bioavailability breakdown and gastrointestinal first-pass diagnostics."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def decompose_oral_bioavailability(
    compound: Compound,
    ind: Individual,
    overrides: dict | None = None,
) -> dict:
    """Decompose oral bioavailability into fraction absorbed (Fa), gut escape (Fg),
    and hepatic escape (Fh), plus compare simulated oral vs IV AUC."""
    model = PBPKModel(compound, ind, **(overrides or {}))
    p = model.p
    q_h = max(ind.liver_flow_total, 1e-12)
    fh = float(np.clip(1.0 - p.cl_hep_blood_l_h / q_h, 0.0, 1.0))
    f_total_pred = float(p.fa * p.fg * fh)

    sim_iv = model.simulate([Dose(0.0, 10.0, "iv")], t_end_h=72.0, dt_h=0.1)
    sim_po = model.simulate([Dose(0.0, 10.0, "oral")], t_end_h=72.0, dt_h=0.1)
    auc_iv = max(float(np.trapezoid(sim_iv["plasma"], sim_iv["time_h"])), 1e-18)
    auc_po = float(np.trapezoid(sim_po["plasma"], sim_po["time_h"]))
    f_sim = float(auc_po / auc_iv)

    return {
        "compound": compound.name,
        "fa": float(p.fa),
        "fg": float(p.fg),
        "fh": fh,
        "f_predicted": f_total_pred,
        "f_simulated": f_sim,
        "first_pass_extraction_total": float(max(0.0, 1.0 - f_total_pred)),
    }


def compare_bioavailability_in_disease(
    compound: Compound,
    base_ind: Individual,
    disease_state: str,
    severity: float = 0.75,
) -> dict[str, dict]:
    """Compare oral bioavailability factors between healthy and diseased individuals."""
    healthy_diag = decompose_oral_bioavailability(compound, base_ind)
    d_ind = apply_disease_state(base_ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, d_ind, state=disease_state, severity=severity)
    diseased_diag = decompose_oral_bioavailability(compound, d_ind, overrides=ov)
    return {
        "healthy": healthy_diag,
        "diseased": diseased_diag,
        "f_ratio_diseased_to_healthy": float(
            diseased_diag["f_predicted"] / max(healthy_diag["f_predicted"], 1e-18)
        ),
    }
