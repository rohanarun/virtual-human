"""Clinical disease states, drug-drug interaction (DDI) factors, and PK/PD summaries.

Translates organ-level physiological alterations (hepatic impairment / cirrhosis,
renal disease / CKD, heart failure) and perpetrator CYP/transporter modulation
into explicit `Individual` and `PBPKModel` parameterizations, plus non-compartmental
and target-engagement summary metrics for clinical and translational evaluation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .compound import Compound
from .partition import kp_all, predict_bp
from .pbpk import Dose, PBPKModel
from .physiology import PORTAL, TISSUES, Individual, make_individual


def apply_disease_state(ind: Individual, state: str, severity: float = 1.0) -> Individual:
    """Return a copy of ``ind`` modified for a clinical disease state.

    Supported states:
    - ``"healthy"`` / ``"normal"``: unchanged individual.
    - ``"hepatic_impairment"`` / ``"cirrhosis"``: reduces hepatic intrinsic
      activity (`enzyme_scale["hepatic"]`), lowers portal/hepatic perfusion and
      MPPGL moderately.
    - ``"renal_impairment"`` / ``"ckd"``: reduces glomerular filtration rate
      (`gfr`) in proportion to ``severity``.
    - ``"heart_failure"``: lowers cardiac output (`cardiac_output`), redistributes
      regional blood flows, and reduces `gfr`.
    """
    if not np.isfinite(severity) or severity < 0.0:
        raise ValueError("severity must be finite and non-negative")
    sev = min(float(severity), 1.0)
    key = state.strip().lower()

    if key in ("healthy", "normal"):
        return replace(ind, label=f"{ind.label} [healthy]")

    if key in ("hepatic_impairment", "cirrhosis"):
        hep_mult = max(0.05, 1.0 - 0.80 * sev)
        flow_mult = max(0.30, 1.0 - 0.45 * sev)
        mppgl_mult = max(0.25, 1.0 - 0.55 * sev)
        new_flows = dict(ind.flows)
        for t in ("liver",) + PORTAL:
            new_flows[t] = new_flows.get(t, 0.0) * flow_mult
        other_tissues = [t for t in TISSUES if t not in (("lung", "liver") + PORTAL)]
        orig_other = sum(ind.flows.get(t, 0.0) for t in other_tissues)
        target_other = max(
            0.05 * ind.cardiac_output,
            ind.cardiac_output - sum(new_flows.get(t, 0.0) for t in ("liver",) + PORTAL),
        )
        if orig_other > 0.0:
            ratio = target_other / orig_other
            for t in other_tissues:
                new_flows[t] = new_flows.get(t, 0.0) * ratio
        new_scale = dict(ind.enzyme_scale)
        new_scale["hepatic"] = new_scale.get("hepatic", 1.0) * hep_mult
        new_scale["CYP3A4"] = new_scale.get("CYP3A4", 1.0) * max(0.10, 1.0 - 0.70 * sev)
        return replace(
            ind,
            flows=new_flows,
            gfr=ind.gfr * max(0.50, 1.0 - 0.30 * sev),
            mppgl=ind.mppgl * mppgl_mult,
            enzyme_scale=new_scale,
            label=f"{ind.label} [hepatic_impairment sev={sev:.2f}]",
        )

    if key in ("renal_impairment", "ckd"):
        gfr_mult = max(0.02, 1.0 - 0.90 * sev)
        return replace(
            ind,
            gfr=ind.gfr * gfr_mult,
            label=f"{ind.label} [renal_impairment sev={sev:.2f}]",
        )

    if key == "heart_failure":
        co_mult = max(0.35, 1.0 - 0.50 * sev)
        new_co = ind.cardiac_output * co_mult
        weights = {
            "kidney": max(0.35, 1.0 - 0.50 * sev),
            "skin": max(0.45, 1.0 - 0.40 * sev),
            "muscle": max(0.50, 1.0 - 0.35 * sev),
        }
        new_flows = {"lung": new_co}
        fixed_sum = 0.0
        for t in TISSUES:
            if t == "lung":
                continue
            base_f = ind.flows.get(t, 0.0)
            if t in weights:
                val = base_f * co_mult * weights[t]
                new_flows[t] = val
                fixed_sum += val
        flex_tissues = [t for t in TISSUES if t != "lung" and t not in weights]
        orig_flex = sum(ind.flows.get(t, 0.0) for t in flex_tissues)
        rem = max(0.05 * new_co, new_co - fixed_sum)
        if orig_flex > 0.0:
            for t in flex_tissues:
                new_flows[t] = ind.flows.get(t, 0.0) * (rem / orig_flex)
        return replace(
            ind,
            flows=new_flows,
            cardiac_output=new_co,
            gfr=ind.gfr * max(0.35, 1.0 - 0.55 * sev),
            label=f"{ind.label} [heart_failure sev={sev:.2f}]",
        )

    raise ValueError(f"Unknown disease state {state!r}")


def disease_model_overrides(
    compound: Compound,
    ind: Individual,
    state: str,
    severity: float = 1.0,
) -> dict:
    """Return compound-level PBPK overrides (e.g. hypoalbuminemia `fu` shift)
    for ``compound`` under a given disease ``state`` and ``severity``."""
    if not np.isfinite(severity) or severity < 0.0:
        raise ValueError("severity must be finite and non-negative")
    sev = min(float(severity), 1.0)
    key = state.strip().lower()
    overrides: dict = {}

    if key in ("hepatic_impairment", "cirrhosis") and compound.fu < 0.9:
        bound_frac = 1.0 - compound.fu
        # Mild hypoalbuminemia increase with cirrhosis while preserving
        # overall clearance reduction when hepatic CLint drops strongly.
        new_fu = min(0.99, compound.fu + bound_frac * 0.12 * sev)
        bp = compound.bp if compound.bp is not None else predict_bp(
            compound.logp, compound.ionization, new_fu, ind.hematocrit
        )
        overrides["fu"] = new_fu
        overrides["bp"] = bp
        overrides["kp"] = kp_all(compound.logp, compound.ionization, new_fu, bp, ind.hematocrit)
    return overrides


def apply_ddi_inhibitor(
    ind: Individual,
    enzyme: str,
    inhibition_fraction: float,
    gut_inhibition_fraction: float | None = None,
) -> Individual:
    """Apply reversible/mechanism-based enzyme inhibition (`0 <= f < 1`) to ``ind``."""
    if not (0.0 <= inhibition_fraction < 1.0):
        raise ValueError("inhibition_fraction must be in [0, 1)")
    f_gut = inhibition_fraction if gut_inhibition_fraction is None else gut_inhibition_fraction
    if not (0.0 <= f_gut < 1.0):
        raise ValueError("gut_inhibition_fraction must be in [0, 1)")
    new_scale = dict(ind.enzyme_scale)
    new_scale[enzyme] = new_scale.get(enzyme, 1.0) * (1.0 - inhibition_fraction)
    if f_gut > 0.0:
        new_scale[f"{enzyme}_gut"] = new_scale.get(f"{enzyme}_gut", 1.0) * (1.0 - f_gut)
    return replace(ind, enzyme_scale=new_scale, label=f"{ind.label} [DDI {enzyme} inh={inhibition_fraction:.2f}]")


def summarize_pkpd(
    model: PBPKModel,
    doses: list[Dose],
    t_end_h: float = 24.0,
    dt_h: float = 0.05,
    ec50_nm: float | None = None,
    emax: float = 1.0,
    hill: float = 1.0,
) -> dict:
    """Compute exposure, terminal half-life, and optional target-occupancy / Emax metrics."""
    sim = model.simulate(doses, t_end_h=t_end_h, dt_h=dt_h)
    t = sim["time_h"]
    plasma = sim["plasma"]
    auc = float(np.trapezoid(plasma, t))
    cmax = float(np.max(plasma))
    tmax_h = float(t[int(np.argmax(plasma))])
    total_oral = sum(d.amount_mg for d in doses if d.route == "oral")
    total_iv = sum(d.amount_mg for d in doses if d.route == "iv")
    route = "oral" if total_oral > 0 and total_iv == 0 else "iv"

    out = {
        "auc_mg_h_l": auc,
        "cmax_mg_l": cmax,
        "tmax_h": tmax_h,
        "effective_half_life_h": float(model.p.effective_half_life_h),
        "terminal_half_life_h": float(model.terminal_half_life_h(route=route)),
        "cl_total_plasma_l_h": float(model.p.cl_total_plasma_l_h),
        "vss_l": float(model.p.vss_l),
        "mass_conserved_error_mg": float(abs(np.sum(sim["state"][-1]) - sum(d.amount_mg for d in doses))),
    }

    if model.compound.target is not None:
        tgt = model.compound.target
        c_tgt = sim[tgt.tissue]
        cu_nm = (c_tgt * model.p.fu / model.p.kp[tgt.tissue]) / model.compound.mw * 1e6
        occ = cu_nm / (cu_nm + tgt.kd_nm)
        out["target_name"] = tgt.name
        out["target_max_occupancy"] = float(np.max(occ))
        out["target_auc_occupancy_h"] = float(np.trapezoid(occ, t))
        if ec50_nm is not None:
            if ec50_nm <= 0 or hill <= 0:
                raise ValueError("ec50_nm and hill must be positive")
            eff = emax * (cu_nm ** hill) / ((ec50_nm ** hill) + (cu_nm ** hill))
            out["pd_max_effect"] = float(eff.max())
            out["pd_auc_effect_h"] = float(np.trapezoid(eff, t))
    return out


def make_disease_cohort(
    n: int,
    state: str,
    severity: float = 1.0,
    seed: int = 42,
) -> list[tuple[Individual, float]]:
    """Generate a virtual clinical cohort of ``(Individual, severity)`` pairs."""
    rng = np.random.default_rng(seed)
    cohort = []
    for i in range(n):
        sex = "male" if rng.random() < 0.5 else "female"
        age = float(rng.uniform(35.0, 75.0))
        height = float(rng.normal(176.0 if sex == "male" else 163.0, 7.0))
        bmi = float(np.clip(rng.normal(26.0, 4.0), 18.0, 38.0))
        mass = bmi * (height / 100.0) ** 2
        base_ind = make_individual(sex=sex, age=age, body_mass=mass, height=height, label=f"subj_{i+1}")
        sev_i = float(np.clip(severity * rng.uniform(0.75, 1.25), 0.05, 1.0))
        d_ind = apply_disease_state(base_ind, state=state, severity=sev_i)
        cohort.append((d_ind, sev_i))
    return cohort
