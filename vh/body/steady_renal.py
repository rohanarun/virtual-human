"""Steady-state accumulation predictors and renal clearance staging helpers."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .dosing import build_regimen
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def predict_steady_state_exposure(
    compound: Compound,
    ind: Individual,
    maintenance_dose_mg: float,
    interval_h: float = 12.0,
    route: str = "oral",
    duration_h: float = 0.0,
    n_cycles: int = 8,
    dt_h: float = 0.1,
    disease_state: str = "healthy",
    severity: float = 0.0,
) -> dict:
    """Simulate multi-cycle dosing to estimate steady-state average, peak, and trough plasma levels."""
    if n_cycles < 1:
        raise ValueError("n_cycles must be at least 1")
    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    model = PBPKModel(compound, subj, **ov)
    reg = build_regimen(
        amount_mg=maintenance_dose_mg,
        interval_h=interval_h,
        n_doses=n_cycles,
        route=route,
        duration_h=duration_h,
    )
    t_end_h = float(interval_h * n_cycles)
    sim = model.simulate(reg, t_end_h=t_end_h, dt_h=dt_h)
    t = sim["time_h"]
    plasma = sim["plasma"]

    last_start = max(0.0, t_end_h - float(interval_h))
    mask = t >= last_start - 1e-9
    t_last = t[mask]
    p_last = plasma[mask]
    css_avg = float(np.trapezoid(p_last, t_last) / max(t_last[-1] - t_last[0], 1e-12)) if len(t_last) > 1 else float(p_last[-1])
    css_max = float(np.max(p_last))
    css_min = float(np.min(p_last))

    first_end = float(interval_h)
    m_first = t <= first_end + 1e-9
    auc_first = float(np.trapezoid(plasma[m_first], t[m_first])) if np.sum(m_first) > 1 else 0.0
    auc_last = float(np.trapezoid(p_last, t_last)) if len(t_last) > 1 else 0.0
    rac = float(auc_last / max(auc_first, 1e-18)) if auc_first > 0.0 else 1.0

    return {
        "compound": compound.name,
        "disease_state": disease_state,
        "n_cycles": int(n_cycles),
        "css_avg_mg_l": css_avg,
        "css_max_mg_l": css_max,
        "css_min_mg_l": css_min,
        "accumulation_index": rac,
    }


def renal_staging_curve(
    compound: Compound,
    base_ind: Individual,
    doses: list[Dose],
    severities: tuple[float, ...] = (0.0, 0.3, 0.6, 0.9),
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
) -> list[dict]:
    """Evaluate PK exposure across progressive renal impairment severities."""
    rows: list[dict] = []
    for sev in severities:
        s_val = float(np.clip(sev, 0.0, 1.0))
        d_ind = apply_disease_state(base_ind, state="renal_impairment", severity=s_val)
        model = PBPKModel(compound, d_ind)
        s = summarize_pkpd(model, doses, t_end_h=t_end_h, dt_h=dt_h)
        rows.append({
            "severity": s_val,
            "gfr_ml_min": float(d_ind.gfr / 0.06),
            "cl_renal_l_h": float(model.p.cl_renal_l_h),
            "auc_mg_h_l": s["auc_mg_h_l"],
            "cmax_mg_l": s["cmax_mg_l"],
        })
    return rows
