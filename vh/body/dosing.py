"""Dose-regimen optimization, multi-dose accumulation, and therapeutic-window evaluation."""

from __future__ import annotations

import numpy as np

from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def build_regimen(
    amount_mg: float,
    interval_h: float,
    n_doses: int,
    start_time_h: float = 0.0,
    route: str = "oral",
    duration_h: float = 0.0,
) -> list[Dose]:
    if amount_mg <= 0.0 or not np.isfinite(amount_mg):
        raise ValueError("amount_mg must be positive and finite")
    if interval_h <= 0.0 or not np.isfinite(interval_h):
        raise ValueError("interval_h must be positive and finite")
    if n_doses < 1:
        raise ValueError("n_doses must be at least 1")
    if route not in ("iv", "oral"):
        raise ValueError(f"Unsupported route {route!r}; expected 'iv' or 'oral'")
    if duration_h < 0.0 or not np.isfinite(duration_h):
        raise ValueError("duration_h must be finite and non-negative")

    t0 = float(start_time_h)
    return [
        Dose(time_h=t0 + k * float(interval_h), amount_mg=float(amount_mg), route=route, duration_h=float(duration_h))
        for k in range(int(n_doses))
    ]


def evaluate_regimen(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    t_end_h: float = 24.0,
    dt_h: float = 0.05,
    min_target_occupancy: float = 0.50,
    max_plasma_mg_l: float | None = None,
    overrides: dict | None = None,
) -> dict:
    if not (0.0 <= min_target_occupancy <= 1.0):
        raise ValueError("min_target_occupancy must be in [0, 1]")
    if max_plasma_mg_l is not None and max_plasma_mg_l <= 0.0:
        raise ValueError("max_plasma_mg_l must be positive")

    model = PBPKModel(compound, ind, **(overrides or {}))
    sim = model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)
    t = sim["time_h"]
    plasma = sim["plasma"]
    cmax = float(np.max(plasma))
    cmin = float(np.min(plasma))
    auc = float(np.trapezoid(plasma, t))

    mid = max(1, len(plasma) // 2)
    auc_first = float(np.trapezoid(plasma[:mid], t[:mid])) if mid > 1 else 0.0
    auc_second = float(np.trapezoid(plasma[mid - 1 :], t[mid - 1 :])) if len(plasma) > mid else auc
    accumulation_ratio = (auc_second / max(auc_first, 1e-18)) if auc_first > 0.0 else 1.0

    result = {
        "compound": compound.name,
        "individual": ind.label,
        "auc_mg_h_l": auc,
        "cmax_mg_l": cmax,
        "cmin_mg_l": cmin,
        "accumulation_ratio": float(accumulation_ratio),
        "within_safety_ceiling": True if max_plasma_mg_l is None else bool(cmax <= max_plasma_mg_l),
        "safety_margin_ratio": None if max_plasma_mg_l is None else float(max_plasma_mg_l / max(cmax, 1e-18)),
    }

    if compound.target is not None:
        tgt = compound.target
        c_tgt = sim[tgt.tissue]
        cu_nm = (c_tgt * model.p.fu / model.p.kp[tgt.tissue]) / compound.mw * 1e6
        occ = cu_nm / (cu_nm + tgt.kd_nm)
        frac_above = float(np.mean(occ >= min_target_occupancy))
        result.update({
            "target": tgt.name,
            "peak_occupancy": float(np.max(occ)),
            "mean_occupancy": float(np.mean(occ)),
            "fraction_time_above_target": frac_above,
            "meets_efficacy_target": bool(frac_above >= 0.50),
        })
    return result


def recommend_maintenance_dose(
    compound: Compound,
    ind: Individual,
    interval_h: float = 8.0,
    n_doses: int = 3,
    route: str = "oral",
    min_target_occupancy: float = 0.50,
    max_plasma_mg_l: float | None = None,
    overrides: dict | None = None,
) -> dict:
    if compound.target is None:
        raise ValueError(f"{compound.name} has no target defined for occupancy-guided dosing")

    t_end_h = float(interval_h * n_doses)
    lo, hi = 0.1, 200.0
    best_dose = hi
    best_eval = None
    for _ in range(20):
        mid_dose = 0.5 * (lo + hi)
        reg = build_regimen(mid_dose, interval_h=interval_h, n_doses=n_doses, route=route)
        ev = evaluate_regimen(
            compound,
            ind,
            reg,
            t_end_h=t_end_h,
            dt_h=0.1,
            min_target_occupancy=min_target_occupancy,
            max_plasma_mg_l=max_plasma_mg_l,
            overrides=overrides,
        )
        safety_ok = ev["within_safety_ceiling"]
        eff_ok = ev.get("fraction_time_above_target", 0.0) >= 0.50
        if eff_ok and safety_ok:
            best_dose = mid_dose
            best_eval = ev
            hi = mid_dose
        elif not safety_ok:
            hi = mid_dose
        else:
            lo = mid_dose

    if best_eval is None:
        reg = build_regimen(hi, interval_h=interval_h, n_doses=n_doses, route=route)
        best_eval = evaluate_regimen(
            compound,
            ind,
            reg,
            t_end_h=t_end_h,
            dt_h=0.1,
            min_target_occupancy=min_target_occupancy,
            max_plasma_mg_l=max_plasma_mg_l,
            overrides=overrides,
        )
        best_dose = hi

    return {
        "recommended_dose_mg": float(best_dose),
        "interval_h": float(interval_h),
        "n_doses": int(n_doses),
        "route": route,
        "evaluation": best_eval,
    }
