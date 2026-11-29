"""Parameter sensitivity analysis and multi-route PK/PD comparison helpers."""

from __future__ import annotations

import numpy as np

from .clinical import summarize_pkpd
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def local_parameter_sensitivity(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    parameters: tuple[str, ...] = ("fu", "clint_scale", "peff_1e4_cm_s", "renal_filtration"),
    perturbation: float = 0.10,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
) -> dict[str, dict[str, float]]:
    """Estimate normalized local elasticity d(log AUC)/d(log param) and d(log Cmax)/d(log param)."""
    if perturbation <= 0.0 or perturbation >= 0.5:
        raise ValueError("perturbation must be in (0, 0.5)")

    base_model = PBPKModel(compound, ind)
    base_pkpd = summarize_pkpd(base_model, doses, t_end_h=t_end_h, dt_h=dt_h)
    base_auc = max(base_pkpd["auc_mg_h_l"], 1e-18)
    base_cmax = max(base_pkpd["cmax_mg_l"], 1e-18)

    out: dict[str, dict[str, float]] = {}
    for param in parameters:
        if param == "fu":
            val_hi = min(0.99, base_model.p.fu * (1.0 + perturbation))
            frac = (val_hi - base_model.p.fu) / max(base_model.p.fu, 1e-12)
            m_hi = PBPKModel(compound, ind, fu=val_hi)
        elif param == "clint_scale":
            val_hi = 1.0 + perturbation
            frac = perturbation
            m_hi = PBPKModel(compound, ind, clint_scale=val_hi)
        elif param == "peff_1e4_cm_s":
            cur_peff = compound.peff_1e4_cm_s if compound.peff_1e4_cm_s is not None else 4.0
            if cur_peff <= 0.0:
                out[param] = {"auc_elasticity": 0.0, "cmax_elasticity": 0.0}
                continue
            val_hi = cur_peff * (1.0 + perturbation)
            frac = perturbation
            m_hi = PBPKModel(compound, ind, peff_1e4_cm_s=val_hi)
        elif param == "renal_filtration":
            cur_rf = compound.renal_filtration
            if cur_rf <= 0.0:
                out[param] = {"auc_elasticity": 0.0, "cmax_elasticity": 0.0}
                continue
            val_hi = cur_rf * (1.0 + perturbation)
            frac = perturbation
            m_hi = PBPKModel(compound, ind, renal_filtration=val_hi)
        else:
            raise ValueError(f"Unsupported sensitivity parameter {param!r}")

        hi_pkpd = summarize_pkpd(m_hi, doses, t_end_h=t_end_h, dt_h=dt_h)
        d_auc_rel = (hi_pkpd["auc_mg_h_l"] - base_auc) / base_auc
        d_cmax_rel = (hi_pkpd["cmax_mg_l"] - base_cmax) / base_cmax
        denom = frac if abs(frac) > 1e-12 else perturbation
        out[param] = {
            "auc_elasticity": float(d_auc_rel / denom),
            "cmax_elasticity": float(d_cmax_rel / denom),
        }
    return out
