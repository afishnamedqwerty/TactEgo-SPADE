"""Comprehensive Verification Suite for Tactile-SPADE v2.0 Architecture & All Gap Closures."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np
import torch

from tactile_spade.stage4.memory import EnvironmentMemory
from tactile_spade.v2 import (
    SURGICAL_INSTRUMENTS,
    ActionChunkedVLAWAMPolicy,
    ControlBarrierSafetyShield,
    FoundationModelConnector,
    RealRobotRolloutLog,
    RealToSimCalibrator,
    SafetyStateSnapshot,
    SASHAMPHierarchicalHarness,
    SimToSimInvarianceGate,
    SoftViscoHyperelasticSolver,
    TactileSPADEV2Orchestrator,
    ThinShellClothSolver,
    ToolMediatedForceEstimator,
    ViscousSurfaceFilmSolver,
    WholeBodyBimanualRetargeter,
    WholeBodyHumanoidModel,
    compile_ir_bundle,
    generate_kitchen_dishwasher_scene,
    generate_living_room_garbage_scene,
    generate_robotic_surgery_scene,
)


def test_scene_ir_compiles_cleanly_to_openusd_mjcf_and_drake_sdf(tmp_path):
    for gen in (generate_living_room_garbage_scene, generate_kitchen_dishwasher_scene, generate_robotic_surgery_scene):
        ir = gen(seed=7)
        bundle = compile_ir_bundle(ir, tmp_path / ir.scene_id)
        usda = bundle["openusd"].read_text(encoding="utf-8")
        mjcf = bundle["mjcf"].read_text(encoding="utf-8")
        sdf = bundle["drake_sdf"].read_text(encoding="utf-8")

        assert "#usda 1.0" in usda and "newton:solver" in usda
        mj_root = ET.fromstring(mjcf)
        assert mj_root.tag == "mujoco"
        assert mj_root.find("./sensor/force") is not None
        sdf_root = ET.fromstring(sdf)
        assert sdf_root.tag == "sdf"
        assert "compliant_hydroelastic" in sdf


def test_sim_to_sim_invariance_gate_passes_valid_and_rejects_solver_exploit():
    gate = SimToSimInvarianceGate()
    ir = generate_living_room_garbage_scene(seed=11, bag_payload_kg=0.6)
    acts = np.tile(np.array([0.0, 0.0, 0.35, 18.0], dtype=np.float32), (20, 1))

    res_ok = gate.verify(ir, acts, inject_solver_exploit=False)
    assert res_ok.passed, f"Valid SceneTaskIR failed Sim-to-Sim gate: {res_ok.reason}"
    assert res_ok.drake_pressure_emd <= 0.08
    assert res_ok.max_pos_disagreement_m <= 0.02

    # 5th Anti-Hacking Layer MUST reject solver-specific exploits where Newton and MuJoCo diverge!
    res_bad = gate.verify(ir, acts, inject_solver_exploit=True)
    assert not res_bad.passed
    assert "sim2sim_pos_diff" in res_bad.reason


def test_multiphysics_cloth_tear_hyperelastic_tissue_and_viscous_wiping():
    # 1. Thin-shell plastic garbage bag tears under extreme stretch, survives gentle lift
    cloth = ThinShellClothSolver(num_envs=2, tear_stress_pa=4.0e4, device="cpu")
    cloth.reset(torch.zeros(2, 3))
    safe_targets = torch.tensor([
        [[-0.15, -0.15, 0.01], [0.15, -0.15, 0.01]],
        [[-0.55, -0.15, 0.01], [0.55, -0.15, 0.01]],  # Extreme over-stretch tears env 1!
    ], dtype=torch.float32)
    c_res = cloth.step(dt=1 / 30.0, pinned_indices=(0, 30), pinned_targets=safe_targets)
    assert not bool(c_res.torn[0].item())
    assert bool(c_res.torn[1].item())

    # 2. Hyperelastic biological tissue Von Mises damage check
    tissue = SoftViscoHyperelasticSolver(youngs_modulus_pa=2.2e4, tear_stress_pa=1.5e4)
    t_res = tissue.evaluate_contact(
        indent_depth_m=torch.tensor([0.002, 0.022]),
        indent_vel_mps=torch.tensor([0.005, 0.05]),
        shear_disp_m=torch.tensor([0.001, 0.015]),
    )
    assert not bool(t_res.damaged_or_punctured[0].item())
    assert bool(t_res.damaged_or_punctured[1].item())

    # 3. Viscous soapy countertop film wiping requires BOTH pressure and shear motion
    film = ViscousSurfaceFilmSolver(num_envs=2, device="cpu")
    film.reset(1.0)
    for _ in range(15):
        f_res = film.step_wipe(
            wiper_xy=torch.zeros(2, 2),
            wiper_radius_m=0.12,
            normal_pressure_pa=torch.tensor([6000.0, 0.0]),   # env 0 wipes with pressure; env 1 floats
            shear_speed_mps=torch.tensor([0.20, 0.20]),
            dt=0.05,
        )
    assert float(f_res.cleanliness_ratio[0].item()) > 0.25
    assert float(f_res.cleanliness_ratio[1].item()) == 0.0


def test_whole_body_bimanual_humanoid_zmp_balance_and_force_closure():
    humanoid = WholeBodyHumanoidModel()
    assert humanoid.num_dof >= 28
    assert humanoid.taxels.num_taxels == 512

    retargeter = WholeBodyBimanualRetargeter(humanoid)
    T = 10
    zs = np.linspace(0.65, 0.90, T)
    l_tgt = np.stack([np.full(T, 0.42), np.full(T, 0.16), zs], axis=-1)
    r_tgt = np.stack([np.full(T, 0.42), np.full(T, -0.16), zs], axis=-1)
    obj_c = np.stack([np.full(T, 0.42), np.zeros(T), zs], axis=-1)

    res = retargeter.retarget_bimanual_task(l_tgt, r_tgt, obj_c, object_mass_kg=3.0, object_mu=0.55)
    assert res.zmp_balanced
    assert res.bimanual_wrench_err_n < 0.25
    # Verify bipedal vertical GRFs balance robot + 3 kg payload weight!
    expected_w = (humanoid.total_mass_kg + 3.0) * 9.81
    actual_grf_z = float(np.mean(res.left_foot_force_w[:, 2] + res.right_foot_force_w[:, 2]))
    assert abs(actual_grf_z - expected_w) < 5.0


def test_surgical_tool_mediated_force_rcm_and_cbf_safety_shield():
    rcm = np.array([0.22, 0.0, 1.02])
    est = ToolMediatedForceEstimator(SURGICAL_INSTRUMENTS["needle_driver"], rcm_port_world=rcm)

    # Aligned shaft through RCM port -> 0 mm deviation & safe tissue stress
    out_ok = est.estimate_step(
        wrist_pos_world=np.array([0.22, 0.0, 1.14]),
        shaft_dir_world=np.array([0.0, 0.0, -1.0]),
        wrist_wrench_6d=np.array([0.02, 0.0, -0.83 - 0.50, 0.0, 0.0, 0.0]),
        finger_pinch_n=0.5,
        tissue_indent_m=0.002,
    )
    assert not out_ok.rcm_violated and out_ok.rcm_deviation_m < 1e-4
    assert not out_ok.tissue_damage_imminent

    # Off-axis shaft -> violates 0.5 mm RCM trocar constraint!
    est2 = ToolMediatedForceEstimator(SURGICAL_INSTRUMENTS["needle_driver"], rcm_port_world=rcm)
    out_bad = est2.estimate_step(
        wrist_pos_world=np.array([0.25, 0.0, 1.14]),
        shaft_dir_world=np.array([0.0, 0.0, -1.0]),
        wrist_wrench_6d=np.zeros(6),
        finger_pinch_n=2.0,
        tissue_indent_m=0.022,
    )
    assert out_bad.rcm_violated
    assert out_bad.tissue_damage_imminent

    # CBF Hard Safety Shield MUST override aggressive grip/lateral commands near fragility & RCM limits!
    shield = ControlBarrierSafetyShield()
    snap = SafetyStateSnapshot(
        current_pressure_pa=13900.0,
        fragility_ceiling_pa=14000.0,
        current_von_mises_pa=14900.0,
        max_von_mises_pa=15000.0,
        current_rcm_dev_m=0.00049,
        max_rcm_dev_m=0.00050,
    )
    u_unsafe = np.array([0.90, 0.0, 0.2, 0.95], dtype=np.float32)
    filt = shield.filter_action(u_unsafe, snap)
    assert filt.intervened
    assert "fragility_pressure_cbf" in filt.active_barriers
    assert "surgical_rcm_corridor_cbf" in filt.active_barriers
    assert float(filt.safe_action[3]) < 0.05
    assert abs(float(filt.safe_action[0])) < 0.05


def test_sash_amp_long_horizon_planner_vla_wam_and_real2sim_orchestrator(tmp_path):
    orch = TactileSPADEV2Orchestrator(device="cpu")
    rep = orch.run_full_v2_demonstration(tmp_path / "v2_out")

    assert (tmp_path / "v2_out" / "v2_architecture_report.json").exists()
    assert len(rep.domains) == 3
    assert all(d.sim2sim_passed for d in rep.domains)
    assert all(d.long_horizon_steps_completed >= 2 for d in rep.domains)
    assert all(d.vla_wam_loss_end < d.vla_wam_loss_start for d in rep.domains)
    assert rep.whole_body_zmp_balanced
    assert rep.surgical_tissue_safe
    # Verify Real-to-Sim System-ID accurately recovered real hardware mu=0.31 and E=2.1e5 Pa!
    assert abs(rep.real2sim_fitted_mu - 0.31) < 0.02
    assert abs(rep.real2sim_fitted_youngs_pa - 2.1e5) / 2.1e5 < 0.05
    assert rep.memory_dossiers_total >= 1


def test_integrations_config_and_live_diagnostic_probe():
    from tactile_spade.v2 import load_integrations_config, probe_all_integrations, render_integration_probe_table

    icfg = load_integrations_config()
    assert icfg.stage2_kinematics_and_physics.primary_gpu_backend == "newton_isaac_lab"
    assert icfg.hardware_and_safety.cbf_hard_safety_shield is True

    items = probe_all_integrations(icfg)
    assert len(items) >= 20
    # All core dependencies (Zarr, Parquet, DuckDB, OSQP) must report LIVE
    core_statuses = {it.component: it.status for it in items if it.category == "Core Runtime"}
    assert core_statuses["Zarr v3 Storage"] == "LIVE"
    assert core_statuses["Apache Parquet Manifests"] == "LIVE"
    assert core_statuses["DuckDB Metadata Store"] == "LIVE"
    assert core_statuses["OSQP SQP & CBF Solver"] == "LIVE"

    table = render_integration_probe_table(items)
    assert "Tactile-SPADE Third-Party Integration Diagnostics" in table
    assert "Cosmos-Transfer 2.5" in table
    assert "NVIDIA Warp / Newton Physics" in table

