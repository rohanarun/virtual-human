"""Additional clinical reference compounds and DDI perpetrator interaction matrices."""

from __future__ import annotations

from .clinical import apply_ddi_inhibitor, apply_disease_state, disease_model_overrides, summarize_pkpd
from .compound import MIDAZOLAM, Compound, EnzymeProcess, Target
from .partition import Ionization
from .pbpk import Dose, PBPKModel
from .physiology import Individual


THEOPHYLLINE = Compound(
    name="theophylline",
    mw=180.16,
    logp=-0.02,
    ionization=Ionization("neutral"),
    fu=0.60,
    bp=0.85,
    enzymes=[
        EnzymeProcess("CYP1A2", 420.0, 120.0, source="literature CYP1A2 IVIVE reference"),
    ],
    renal_filtration=0.25,
    peff_1e4_cm_s=5.5,
    gut_enzymes=(),
    target=Target("phosphodiesterase / adenosine A1-A2A", "lung", 12000.0, source="reference bronchodilator target", effect_label="bronchodilator_occupancy"),
    notes="CYP1A2 probe substrate; predominantly hepatic metabolism with modest renal clearance.",
)

WARFARIN_S = Compound(
    name="s_warfarin",
    mw=308.33,
    logp=2.74,
    ionization=Ionization("acid", 5.0),
    fu=0.01,
    bp=0.55,
    enzymes=[
        EnzymeProcess("CYP2C9", 190.0, 4.0, source="literature S-warfarin CYP2C9 reference"),
    ],
    renal_filtration=0.0,
    peff_1e4_cm_s=6.0,
    gut_enzymes=(),
    target=Target("VKORC1", "liver", 2.0, source="vitamin K epoxide reductase target", effect_label="vkorc1_occupancy"),
    notes="High protein binding (fu ~ 0.01), low hepatic extraction, CYP2C9-cleared anticoagulant.",
)

CLINICAL_COMPOUNDS: dict[str, Compound] = {
    "midazolam": MIDAZOLAM,
    "theophylline": THEOPHYLLINE,
    "s_warfarin": WARFARIN_S,
}


def evaluate_ddi_matrix(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    inhibitors: dict[str, tuple[str, float]],
    t_end_h: float = 24.0,
    dt_h: float = 0.05,
) -> dict[str, dict]:
    """Evaluate baseline vs multiple perpetrator enzyme inhibitors (`name -> (enzyme, inhibition_fraction)`)."""
    base_model = PBPKModel(compound, ind)
    base_summary = summarize_pkpd(base_model, doses, t_end_h=t_end_h, dt_h=dt_h)
    base_auc = max(base_summary["auc_mg_h_l"], 1e-18)

    out: dict[str, dict] = {
        "baseline": {**base_summary, "auc_ratio": 1.0, "cmax_ratio": 1.0},
    }
    base_cmax = max(base_summary["cmax_mg_l"], 1e-18)

    for label, (enzyme, frac) in inhibitors.items():
        inh_ind = apply_ddi_inhibitor(ind, enzyme=enzyme, inhibition_fraction=frac)
        inh_summary = summarize_pkpd(PBPKModel(compound, inh_ind), doses, t_end_h=t_end_h, dt_h=dt_h)
        out[label] = {
            **inh_summary,
            "enzyme": enzyme,
            "inhibition_fraction": float(frac),
            "auc_ratio": float(inh_summary["auc_mg_h_l"] / base_auc),
            "cmax_ratio": float(inh_summary["cmax_mg_l"] / base_cmax),
        }
    return out


def predict_disease_adjusted_dose(
    compound: Compound,
    ind: Individual,
    reference_dose_mg: float,
    route: str,
    state: str,
    severity: float = 0.75,
    t_end_h: float = 24.0,
    dt_h: float = 0.05,
) -> dict:
    """Scale a candidate dose proportionally to match baseline AUC in a disease state."""
    if reference_dose_mg <= 0.0:
        raise ValueError("reference_dose_mg must be positive")
    doses = [Dose(0.0, float(reference_dose_mg), route)]
    healthy_pkpd = summarize_pkpd(PBPKModel(compound, ind), doses, t_end_h=t_end_h, dt_h=dt_h)
    d_ind = apply_disease_state(ind, state, severity=severity)
    ov = disease_model_overrides(compound, d_ind, state, severity=severity)
    dis_pkpd = summarize_pkpd(PBPKModel(compound, d_ind, **ov), doses, t_end_h=t_end_h, dt_h=dt_h)

    dis_auc = max(dis_pkpd["auc_mg_h_l"], 1e-18)
    scale = healthy_pkpd["auc_mg_h_l"] / dis_auc
    adj_dose = float(reference_dose_mg * scale)
    adj_pkpd = summarize_pkpd(
        PBPKModel(compound, d_ind, **ov),
        [Dose(0.0, adj_dose, route)],
        t_end_h=t_end_h,
        dt_h=dt_h,
    )
    return {
        "compound": compound.name,
        "disease_state": state,
        "severity": float(severity),
        "reference_dose_mg": float(reference_dose_mg),
        "adjusted_dose_mg": adj_dose,
        "dose_multiplier": float(scale),
        "healthy_auc_mg_h_l": healthy_pkpd["auc_mg_h_l"],
        "unadjusted_disease_auc_mg_h_l": dis_pkpd["auc_mg_h_l"],
        "adjusted_disease_auc_mg_h_l": adj_pkpd["auc_mg_h_l"],
    }
