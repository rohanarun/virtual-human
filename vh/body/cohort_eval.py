"""Virtual population clinical trial simulation and subgroup sensitivity metrics."""

from __future__ import annotations

import numpy as np

from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import Compound
from .pbpk import Dose, PBPKModel
from .physiology import sample_population


def simulate_cohort_outcomes(
    compound: Compound,
    doses: list[Dose],
    n_subjects: int = 25,
    disease_state: str = "healthy",
    severity: float = 0.6,
    seed: int = 101,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    max_plasma_mg_l: float | None = None,
) -> dict:
    """Simulate a cohort of virtual individuals and summarize exposure/safety distributions."""
    if n_subjects < 1:
        raise ValueError("n_subjects must be at least 1")

    pop = sample_population(n_subjects, seed=seed)
    aucs = []
    cmaxes = []
    term_t_halfs = []
    exceedances = 0

    for ind in pop:
        subj = apply_disease_state(ind, disease_state, severity=severity)
        ov = disease_model_overrides(compound, subj, disease_state, severity=severity)
        model = PBPKModel(compound, subj, **ov)
        s = summarize_pkpd(model, doses, t_end_h=t_end_h, dt_h=dt_h)
        aucs.append(s["auc_mg_h_l"])
        cmaxes.append(s["cmax_mg_l"])
        if np.isfinite(s["terminal_half_life_h"]):
            term_t_halfs.append(s["terminal_half_life_h"])
        if max_plasma_mg_l is not None and s["cmax_mg_l"] > max_plasma_mg_l:
            exceedances += 1

    auc_arr = np.asarray(aucs, dtype=float)
    cmax_arr = np.asarray(cmaxes, dtype=float)

    return {
        "compound": compound.name,
        "disease_state": disease_state,
        "n_subjects": int(n_subjects),
        "auc_median_mg_h_l": float(np.median(auc_arr)),
        "auc_p05_mg_h_l": float(np.percentile(auc_arr, 5)),
        "auc_p95_mg_h_l": float(np.percentile(auc_arr, 95)),
        "cmax_median_mg_l": float(np.median(cmax_arr)),
        "cmax_p95_mg_l": float(np.percentile(cmax_arr, 95)),
        "terminal_half_life_median_h": float(np.median(term_t_halfs)) if term_t_halfs else float("inf"),
        "ceiling_exceedance_rate": float(exceedances / n_subjects),
    }
