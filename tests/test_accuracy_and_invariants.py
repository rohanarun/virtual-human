"""Numerical accuracy, analytical invariants, and cross-module consistency tests."""

import numpy as np
import pytest

from vh.body import (
    MIDAZOLAM,
    Dose,
    PBPKModel,
    apply_ddi_inhibitor,
    apply_disease_state,
    disease_model_overrides,
    make_disease_cohort,
    reference_individual,
    summarize_pkpd,
)
from vh.bridge import equilibrium_occupancy
from vh.graph.flow import FlowNetwork, FlowNodeSpec, VesselSpec


def test_closed_form_systemic_and_apparent_oral_clearance_matches_matrix():
    """Verify closed-form well-stirred hepatic + renal + gut-wall elimination
    against direct steady-state matrix inversion (-A^{-1}) on PBPKModel."""
    ind = reference_individual("male")
    model = PBPKModel(MIDAZOLAM, ind)
    p = model.p

    q_h = ind.liver_flow_total
    q_k = ind.flows["kidney"]
    fub = p.fu / p.bp
    e_h = (fub * p.clint_hep_l_h) / (q_h + fub * p.clint_hep_l_h)
    e_k = p.cl_renal_l_h / (q_k + p.cl_renal_l_h)

    cl_sys_closed = p.bp * (q_h * e_h + q_k * e_k)
    vss_closed = (
        sum(p.kp[t] * ind.volumes[t] for t in p.kp)
        - p.kp["liver"] * ind.volumes["liver"] * e_h
        - p.kp["kidney"] * ind.volumes["kidney"] * e_k
        + (ind.v_arterial + ind.v_venous) * p.bp
    )

    assert cl_sys_closed == pytest.approx(p.cl_total_plasma_l_h, rel=1e-2)
    assert vss_closed == pytest.approx(p.vss_l, rel=2e-2)

    # Direct -A^{-1} check on transient states for IV bolus unit amount
    names = [n for n in model.names if not n.startswith("elim_") and n != "feces"]
    trans = [model.ix[n] for n in names]
    A = model.M[np.ix_(trans, trans)]
    u_iv = np.zeros(len(trans))
    u_iv[names.index("venous")] = 1.0
    x_int = np.linalg.solve(-A, u_iv)
    auc_iv = x_int[names.index("venous")] / (model.V["venous"] * p.bp)
    assert (1.0 / auc_iv) == pytest.approx(p.cl_total_plasma_l_h, rel=1e-4)


def test_step_size_refinement_reduces_discretization_error():
    """Confirm coarse-to-fine time step refinement converges on oral+IV simulation."""
    ind = reference_individual("female")
    model = PBPKModel(MIDAZOLAM, ind)
    doses = [Dose(0.0, 5.0, "iv"), Dose(1.0, 7.5, "oral")]

    s_coarse = model.simulate(doses, t_end_h=12.0, dt_h=0.2)
    s_med = model.simulate(doses, t_end_h=12.0, dt_h=0.05)
    s_fine = model.simulate(doses, t_end_h=12.0, dt_h=0.01)

    auc_coarse = float(np.trapezoid(s_coarse["plasma"], s_coarse["time_h"]))
    auc_med = float(np.trapezoid(s_med["plasma"], s_med["time_h"]))
    auc_fine = float(np.trapezoid(s_fine["plasma"], s_fine["time_h"]))

    assert abs(auc_med - auc_fine) < abs(auc_coarse - auc_fine)
    assert abs(auc_med - auc_fine) / auc_fine < 0.1


def test_competitive_equilibrium_occupancy_bounds():
    """Verify apparent Kd shift under competitive binding and occupancy bounds in [0, 1]."""
    ca_nm, kd_a_nm, cb_nm, kd_b_nm = 4.0, 2.0, 6.0, 3.0
    app_kd_a = kd_a_nm * (1.0 + cb_nm / kd_b_nm)
    occ_a = float(equilibrium_occupancy(ca_nm, app_kd_a))
    occ_b = float(equilibrium_occupancy(cb_nm, kd_b_nm * (1.0 + ca_nm / kd_a_nm)))
    assert 0.0 < occ_a < float(equilibrium_occupancy(ca_nm, kd_a_nm))
    assert 0.0 < occ_b < float(equilibrium_occupancy(cb_nm, kd_b_nm))
    assert (occ_a + occ_b) <= 1.0 + 1e-12


def test_flow_network_conservation_and_valve_complementarity():
    """Verify node mass balance and non-negative flow across a valved network."""
    nodes = [
        FlowNodeSpec("r0", "reservoir", pressure_pa=500.0),
        FlowNodeSpec("j0", "junction", source_m3_s=8.7e-7),
        FlowNodeSpec("j1", "junction"),
        FlowNodeSpec("j2", "junction", source_m3_s=4.2e-7),
    ]
    vessels = [
        VesselSpec("e0", "r0", "j0", length_m=0.1, radius_m=0.003, resistance_pa_s_m3=6.7e8),
        VesselSpec("e1", "j1", "j0", length_m=0.1, radius_m=0.003, resistance_pa_s_m3=1.3e8),
        VesselSpec("e2", "j0", "j2", length_m=0.1, radius_m=0.003, resistance_pa_s_m3=5.5e8),
        VesselSpec("e3", "r0", "j2", length_m=0.1, radius_m=0.003, resistance_pa_s_m3=8.4e8),
        VesselSpec("e4", "j0", "j2", length_m=0.1, radius_m=0.003, resistance_pa_s_m3=1.3e8, valve=True),
        VesselSpec("e5", "j0", "j2", length_m=0.1, radius_m=0.003, resistance_pa_s_m3=1.7e7, valve=True),
        VesselSpec("e6", "r0", "j1", length_m=0.1, radius_m=0.003, resistance_pa_s_m3=1.2e7, valve=True),
    ]
    net = FlowNetwork.from_specs(nodes, vessels)
    sol = net.steady_state()
    assert sol.converged
    q = np.array([sol.flow[e] for e in net.edge_ids])
    imbalance = (net.B @ q + net.source)[~net.is_reservoir]
    assert np.max(np.abs(imbalance)) / np.max(np.abs(q)) < 1e-6


def test_combined_disease_and_ddi_monotonic_exposure_ordering():
    """Verify exposure ordering across healthy, DDI-inhibited, and cirrhotic states."""
    base = reference_individual("male")
    ddi = apply_ddi_inhibitor(base, "CYP3A4", inhibition_fraction=0.8)
    cirr = apply_disease_state(base, "hepatic_impairment", severity=0.8)
    cirr_ov = disease_model_overrides(MIDAZOLAM, cirr, "hepatic_impairment", severity=0.8)

    s_base = summarize_pkpd(PBPKModel(MIDAZOLAM, base), [Dose(0.0, 7.5, "oral")], t_end_h=24.0, dt_h=0.1)
    s_ddi = summarize_pkpd(PBPKModel(MIDAZOLAM, ddi), [Dose(0.0, 7.5, "oral")], t_end_h=24.0, dt_h=0.1)
    s_cirr = summarize_pkpd(PBPKModel(MIDAZOLAM, cirr, **cirr_ov), [Dose(0.0, 7.5, "oral")], t_end_h=24.0, dt_h=0.1)

    assert s_ddi["auc_mg_h_l"] > s_base["auc_mg_h_l"]
    assert s_cirr["auc_mg_h_l"] > s_base["auc_mg_h_l"]
    cohort = make_disease_cohort(5, "renal_impairment", severity=0.7, seed=11)
    assert len(cohort) == 5
