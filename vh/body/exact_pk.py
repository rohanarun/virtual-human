"""Analytical matrix-exponential steady-state and clearance diagnostics."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import expm

from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def exact_periodic_steady_state(
    model: PBPKModel,
    dose_mg: float,
    interval_h: float,
    route: str = "oral",
    infusion_duration_h: float = 0.0,
    dt_h: float = 0.05,
) -> dict:
    """Compute exact closed-form periodic steady-state x* = (I - E)^{-1} b for repeated dosing.

    For linear time-invariant PBPK dynamics x(t+tau) = E x(t) + b over dosing interval tau,
    the unique periodic steady state just before a dose satisfies (I - E) x_pre = b, and
    immediately post-dose satisfies x_post = x_pre + u_dose. This avoids multi-cycle
    truncation error for slow-clearing drugs or long intervals.
    """
    if dose_mg <= 0.0:
        raise ValueError("dose_mg must be positive")
    if interval_h <= 0.0:
        raise ValueError("interval_h must be positive")
    if route not in ("iv", "oral"):
        raise ValueError(f"Unsupported route {route!r}; expected 'iv' or 'oral'")

    n = model.M.shape[0]
    active_idx = [i for i, name in enumerate(model.names) if name not in model.SINKS]
    idx_map = {orig_i: sub_i for sub_i, orig_i in enumerate(active_idx)}

    if route == "iv" and infusion_duration_h > 0.0:
        dur = min(float(infusion_duration_h), float(interval_h))
        rem = max(0.0, float(interval_h) - dur)
        E1, f1 = model.propagator(dur, float(dose_mg) / dur)
        E2, f2 = model.propagator(rem, 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            E = E2 @ E1
        b = E2 @ f1 + f2
        E_sub = E[np.ix_(active_idx, active_idx)]
        b_sub = b[active_idx]
        x_pre_sub = np.linalg.solve(np.eye(len(active_idx)) - E_sub, b_sub)
        x_pre = np.zeros(n)
        for orig_i, sub_i in idx_map.items():
            x_pre[orig_i] = x_pre_sub[sub_i]
        x_post = x_pre.copy()
    else:
        E, _ = model.propagator(float(interval_h), 0.0)
        u0 = np.zeros(n)
        if route == "oral":
            u0[model.ix["stomach"]] = float(dose_mg)
        else:
            u0[model.ix["venous"]] = float(dose_mg)
        b = E @ u0
        E_sub = E[np.ix_(active_idx, active_idx)]
        b_sub = b[active_idx]
        x_pre_sub = np.linalg.solve(np.eye(len(active_idx)) - E_sub, b_sub)
        x_pre = np.zeros(n)
        for orig_i, sub_i in idx_map.items():
            x_pre[orig_i] = x_pre_sub[sub_i]
        x_post = x_pre + u0

    # Sample trajectory across one interval starting from x_post
    n_steps = max(2, int(round(float(interval_h) / float(dt_h))) + 1)
    grid = np.linspace(0.0, float(interval_h), n_steps)
    xs = np.zeros((n_steps, n))
    xs[0] = x_post
    cur = x_post.copy()
    for i in range(1, n_steps):
        step_h = float(grid[i] - grid[i - 1])
        inf_rate = float(dose_mg) / float(infusion_duration_h) if (route == "iv" and infusion_duration_h > 0.0 and grid[i - 1] < infusion_duration_h) else 0.0
        Ei, fi = model.propagator(step_h, inf_rate)
        cur = Ei @ cur + fi
        xs[i] = cur

    obs = model.observe(xs)
    plasma = np.asarray(obs["plasma"], dtype=float)
    auc_tau = float(np.trapezoid(plasma, grid))

    return {
        "compound": model.compound.name,
        "route": route,
        "interval_h": float(interval_h),
        "css_min_mg_l": float(np.min(plasma)),
        "css_avg_mg_l": float(auc_tau / float(interval_h)),
        "css_max_mg_l": float(np.max(plasma)),
        "auc_interval_mg_h_l": auc_tau,
        "accumulation_index": float(1.0 / max(1.0 - float(np.max(np.linalg.eigvals(E_sub).real)), 1e-12)),
        "swing_mg_l": float(float(np.max(plasma)) - float(np.min(plasma))),
        "fluctuation_index": float((float(np.max(plasma)) - float(np.min(plasma))) / max(float(auc_tau / float(interval_h)), 1e-18)),
        "peak_to_trough_ratio": float(float(np.max(plasma)) / max(float(np.min(plasma)), 1e-18)),
        "cl_total_plasma_l_h": float(model.p.cl_total_plasma_l_h),
        "vss_l": float(model.p.vss_l),
        "effective_half_life_h": float(model.p.effective_half_life_h),
        "terminal_half_life_h": float(model.terminal_half_life_h(route=route)),
    }


def exact_steady_state_parameter_sweep(
    model: PBPKModel,
    dose_mg: float,
    interval_h: float,
    route: str = "oral",
    scales: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5),
    parameter: str = "clint_scale",
) -> list[dict]:
    """Sweep a scalar model override parameter across exact periodic steady states."""
    if not scales:
        raise ValueError("scales must be non-empty")
    if parameter not in ("clint_scale", "fu", "peff_1e4_cm_s"):
        raise ValueError(f"Unsupported parameter {parameter!r}")
    rows: list[dict] = []
    base_ov = dict(model.overrides)
    for sc in scales:
        val = float(sc)
        if parameter == "fu":
            val = float(np.clip(model.p.fu * val, 1e-4, 0.99))
        elif parameter == "peff_1e4_cm_s":
            base_peff = float(model.compound.peff_1e4_cm_s or 1.0)
            val = max(1e-4, base_peff * val)
        ov = dict(base_ov)
        ov[parameter] = val
        m_sc = PBPKModel(model.compound, model.ind, **ov)
        ss = exact_periodic_steady_state(m_sc, dose_mg=dose_mg, interval_h=interval_h, route=route)
        rows.append({
            "scale": float(sc),
            "parameter_value": val,
            "css_min_mg_l": ss["css_min_mg_l"],
            "css_avg_mg_l": ss["css_avg_mg_l"],
            "css_max_mg_l": ss["css_max_mg_l"],
            "auc_interval_mg_h_l": ss["auc_interval_mg_h_l"],
        })
    return rows


def solve_exact_steady_state_dose(
    model: PBPKModel,
    interval_h: float,
    target_css_avg_mg_l: float,
    route: str = "oral",
    infusion_duration_h: float = 0.0,
) -> float:
    """Solve analytically for the per-interval dose achieving a target average steady-state plasma concentration."""
    if target_css_avg_mg_l <= 0.0:
        raise ValueError("target_css_avg_mg_l must be positive")
    unit_ss = exact_periodic_steady_state(
        model,
        dose_mg=1.0,
        interval_h=interval_h,
        route=route,
        infusion_duration_h=infusion_duration_h,
    )
    unit_avg = max(float(unit_ss["css_avg_mg_l"]), 1e-18)
    return float(target_css_avg_mg_l / unit_avg)


def exact_steady_state_spectral_analysis(
    model: PBPKModel,
    interval_h: float,
    route: str = "oral",
) -> dict:
    """Compute exact modal relaxation and steady-state convergence diagnostics from E = exp(M_sub * tau)."""
    if interval_h <= 0.0:
        raise ValueError("interval_h must be positive")
    if route not in ("iv", "oral"):
        raise ValueError(f"Unsupported route {route!r}; expected 'iv' or 'oral'")

    active_idx = [i for i, name in enumerate(model.names) if name not in model.SINKS]
    if route == "iv":
        reachable = set(model._iv_reachable_indices())
        sub_idx = [i for i in active_idx if i in reachable]
        if not sub_idx:
            sub_idx = active_idx
    else:
        sub_idx = active_idx

    M_sub = model.M[np.ix_(sub_idx, sub_idx)]
    E_sub = expm(M_sub * float(interval_h))
    eigvals = np.linalg.eigvals(E_sub)
    mags = np.abs(eigvals)
    rho = float(np.max(mags)) if len(mags) else 0.0
    subdominant = sorted(float(x) for x in mags)
    second_rho = subdominant[-2] if len(subdominant) >= 2 else 0.0

    # Number of cycles to shrink worst non-unit transient mode below 1% (rho^k < 0.01)
    if 0.0 < rho < 1.0:
        cycles_to_99 = int(np.ceil(np.log(0.01) / np.log(rho)))
        half_cycles = float(np.log(0.5) / np.log(rho))
    else:
        cycles_to_99 = 1 if rho <= 0.0 else 10**9
        half_cycles = 0.0

    # Exact closed-form asymptotic multi-dose accumulation ratio R_inf = 1 / (1 - rho) when 0 <= rho < 1
    acc_ratio = float(1.0 / (1.0 - rho)) if 0.0 <= rho < 1.0 else float("inf")

    return {
        "compound": model.compound.name,
        "route": route,
        "interval_h": float(interval_h),
        "dominant_multiplier": rho,
        "subdominant_multiplier": second_rho,
        "half_cycles_to_steady_state": half_cycles,
        "cycles_to_99pct_steady_state": cycles_to_99,
        "asymptotic_accumulation_factor": acc_ratio,
        "is_contractive": bool(rho < 1.0),
    }


def exact_periodic_steady_state_schedule(
    model: PBPKModel,
    dose_mg: float,
    intervals_h: tuple[float, ...] | list[float],
    route: str = "oral",
    infusion_duration_h: float = 0.0,
    dt_h: float = 0.05,
) -> list[dict]:
    """Evaluate exact closed-form periodic steady states across multiple dosing intervals."""
    if not intervals_h:
        raise ValueError("intervals_h must be non-empty")
    rows: list[dict] = []
    for tau in intervals_h:
        ss = exact_periodic_steady_state(
            model,
            dose_mg=dose_mg,
            interval_h=float(tau),
            route=route,
            infusion_duration_h=infusion_duration_h,
            dt_h=dt_h,
        )
        rows.append(ss)
    return rows


def predict_steady_state_clinical_state(
    compound: Compound,
    ind: Individual,
    dose_mg: float,
    interval_h: float,
    route: str = "oral",
    disease_state: str = "healthy",
    severity: float = 0.0,
    infusion_duration_h: float = 0.0,
    dt_h: float = 0.05,
) -> dict:
    """Predict exact closed-form periodic steady state under a clinical disease state."""
    d_ind = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, d_ind, state=disease_state, severity=severity)
    model = PBPKModel(compound, d_ind, **ov)
    ss = exact_periodic_steady_state(
        model,
        dose_mg=dose_mg,
        interval_h=interval_h,
        route=route,
        infusion_duration_h=infusion_duration_h,
        dt_h=dt_h,
    )
    ss["disease_state"] = disease_state
    ss["severity"] = float(min(max(severity, 0.0), 1.0))
    return ss


def predict_steady_state_ddi(
    compound: Compound,
    ind: Individual,
    dose_mg: float,
    interval_h: float,
    enzyme: str,
    inhibition_fraction: float,
    route: str = "oral",
    gut_inhibition_fraction: float | None = None,
    infusion_duration_h: float = 0.0,
    dt_h: float = 0.05,
) -> dict:
    """Predict exact periodic steady state and AUC fold-change under enzyme inhibition DDI."""
    from .clinical import apply_ddi_inhibitor

    baseline = exact_periodic_steady_state(
        PBPKModel(compound, ind),
        dose_mg=dose_mg,
        interval_h=interval_h,
        route=route,
        infusion_duration_h=infusion_duration_h,
        dt_h=dt_h,
    )
    ddi_ind = apply_ddi_inhibitor(
        ind,
        enzyme=enzyme,
        inhibition_fraction=inhibition_fraction,
        gut_inhibition_fraction=gut_inhibition_fraction,
    )
    inhibited = exact_periodic_steady_state(
        PBPKModel(compound, ddi_ind),
        dose_mg=dose_mg,
        interval_h=interval_h,
        route=route,
        infusion_duration_h=infusion_duration_h,
        dt_h=dt_h,
    )
    base_auc = max(float(baseline["auc_interval_mg_h_l"]), 1e-18)
    inhibited["enzyme"] = enzyme
    inhibited["inhibition_fraction"] = float(inhibition_fraction)
    inhibited["auc_fold_change"] = float(inhibited["auc_interval_mg_h_l"] / base_auc)
    inhibited["css_avg_fold_change"] = float(
        inhibited["css_avg_mg_l"] / max(float(baseline["css_avg_mg_l"]), 1e-18)
    )
    return inhibited
