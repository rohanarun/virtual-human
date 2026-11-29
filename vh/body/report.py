"""Structured clinical PK/PD & disease risk report builder."""

from __future__ import annotations

from .absorption import decompose_oral_bioavailability
from .biomarkers import assess_organ_risk
from .cardiotoxicity import assess_cardiac_risk
from .clinical import apply_disease_state, disease_model_overrides, summarize_pkpd
from .cns_barrier import assess_cns_penetration
from .compound import Compound
from .hepatic_shunt import classify_hepatic_extraction
from .pbpk import Dose, PBPKModel
from .physiology import Individual


def build_clinical_assessment(
    compound: Compound,
    ind: Individual,
    doses: list[Dose],
    disease_state: str = "healthy",
    severity: float = 0.0,
    t_end_h: float = 24.0,
    dt_h: float = 0.1,
    ec50_nm: float | None = 2.0,
    herg_ic50_nm: float = 1000.0,
) -> dict:
    """Assemble a unified PK/PD, oral bioavailability, organ risk, CNS, and cardiac assessment."""
    subj = apply_disease_state(ind, state=disease_state, severity=severity)
    ov = disease_model_overrides(compound, subj, state=disease_state, severity=severity)
    model = PBPKModel(compound, subj, **ov)

    pkpd = summarize_pkpd(model, doses, t_end_h=t_end_h, dt_h=dt_h, ec50_nm=ec50_nm)
    hep = classify_hepatic_extraction(compound, subj, overrides=ov)
    bio = decompose_oral_bioavailability(compound, subj, overrides=ov)
    organ = assess_organ_risk(compound, subj, doses, t_end_h=t_end_h, dt_h=dt_h, overrides=ov)
    cns = assess_cns_penetration(compound, subj, doses, t_end_h=t_end_h, dt_h=dt_h, disease_state=disease_state, severity=severity)
    cardiac = assess_cardiac_risk(compound, subj, doses, herg_ic50_nm=herg_ic50_nm, t_end_h=t_end_h, dt_h=dt_h, disease_state=disease_state, severity=severity)

    any_risk = bool(organ["high_risk"] or cardiac["elevated_arrhythmia_risk"])
    return {
        "compound": compound.name,
        "individual": subj.label,
        "disease_state": disease_state,
        "severity": float(severity),
        "any_risk_flag": any_risk,
        "pkpd": pkpd,
        "hepatic": hep,
        "oral_bioavailability": bio,
        "organ_risk": organ,
        "cns": cns,
        "cardiac": cardiac,
    }
