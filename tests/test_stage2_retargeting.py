"""Tests for Stage 2: URDF Kinematics, MANO->URDF Mapping, Inverse Dynamics, SQP, Compliant SDF & Calibration."""

from __future__ import annotations

import numpy as np
import torch

from tactile_spade.config import load_config
from tactile_spade.math_utils import AnalyticObjectSDF
from tactile_spade.stage1 import Stage1IngestionPipeline, generate_synthetic_egocentric_stream
from tactile_spade.stage2 import (
    DrakeHydroelasticCalibrationHarness,
    GPUCompliantSDFTacLayer,
    PhysicsHypothesis,
    Stage2RetargetingPipeline,
    compute_required_object_wrench,
)
from tactile_spade.storage import TactileZarrParquetStore


def test_allegro_urdf_kinematics_and_tactile_mapping():
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)
    assert s2.robot.num_dof == 22
    assert s2.robot.taxels.num_taxels == 1024
    assert s2.robot.taxels.num_pads == 16
    assert len(s2.robot.urdf_hash) == 64

    # Step 2A: W_{MANO -> URDF} shape (1024, 778), row-normalized, reallocates pinky onto ring finger
    W = s2.mapper.W
    assert W.shape == (1024, 778)
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-4)
    # Check pinky vertices (region 4: distal_pinky) have non-zero OT reallocation weight to robot taxels
    pinky_v = np.where(s2.mano.vertex_region_ids == 4)[0]
    assert float(W[:, pinky_v].sum()) > 1.0


def test_inverse_dynamics_recovers_gravity_opposing_wrench():
    T = 20
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()
    hyp = PhysicsHypothesis(mass_kg=0.25, inertia_diag=np.array([1e-4, 1e-4, 1e-4]), mu_static=0.5, mu_dynamic=0.4)
    w = compute_required_object_wrench(poses, dt=1.0 / 30.0, hypothesis=hyp)
    # Static hold requires Fz = +m * g = 0.25 * 9.81 = 2.4525 N upward
    assert np.allclose(w[:, 2], 0.25 * 9.81, atol=1e-3)
    assert np.allclose(w[:, :2], 0.0, atol=1e-3)


def test_compliant_sdf_tactile_layer_hunt_crossley_and_dr():
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)
    layer = GPUCompliantSDFTacLayer(s2.robot, cfg.simulator.compliant_tactile, max_contacts=32, device="cpu")
    sdf = AnalyticObjectSDF("sphere", (0.04, 0.04, 0.04))

    # Place taxels indenting the sphere by 2 mm
    taxel_pos = torch.zeros(2, 1024, 3)
    taxel_pos[:, :64, 0] = 0.038  # 2 mm inside r=0.04
    taxel_pos[:, 64:, 0] = 0.15   # far outside
    taxel_vel = torch.zeros_like(taxel_pos)
    taxel_vel[:, :64, 2] = 0.05   # upward tangential velocity -> shear!

    out = layer.compute_tactile_step(
        taxel_pos=taxel_pos,
        taxel_vel=taxel_vel,
        obj_pos=torch.zeros(2, 3),
        obj_rot=torch.eye(3).unsqueeze(0).repeat(2, 1, 1),
        obj_vel_lin=torch.zeros(2, 3),
        obj_vel_ang=torch.zeros(2, 3),
        object_sdf=sdf,
        mu=0.5,
    )
    assert float(out.taxel_pressure_pa[:, :64].mean().item()) > 10.0
    assert float(out.taxel_pressure_pa[:, 64:].max().item()) == 0.0
    # Verify non-zero upward tangential shear force recovered on object!
    assert float(out.object_net_wrench[0, 2].item()) > 0.0

    dr_img = layer.apply_sensor_domain_randomization(out.canonical_pressure_img)
    assert dr_img.shape == (2, 16, 8, 8)
    assert float(dr_img.min().item()) >= 0.0


def test_stage2_full_retargeting_and_replay_gate(tmp_path):
    cfg = load_config()
    store = TactileZarrParquetStore(tmp_path / "store")
    s1 = Stage1IngestionPipeline(cfg, store=store)
    stream = generate_synthetic_egocentric_stream(num_frames=24)
    arts1, _ = s1.ingest_streams([stream])

    s2 = Stage2RetargetingPipeline(cfg, store=store)
    arts2, sum2 = s2.process_batch([(arts1[0].episode, arts1[0].asset.sdf)], max_hypotheses=3)
    assert arts2[0].gate.passed, f"Stage 2 gate failed: {arts2[0].gate}"
    assert sum2["admission_rate"] == 1.0
    assert arts2[0].gate.max_pos_err_m <= cfg.stage2.gate.max_pos_err_m
    assert arts2[0].gate.max_rot_err_deg <= cfg.stage2.gate.max_rot_err_deg

    # Verify Zarr v3 + Parquet persistence of VerifiedRobotEpisode
    reloaded = store.load_robot_episode(arts2[0].episode.episode_id)
    assert reloaded.urdf_hash == s2.robot.urdf_hash
    assert reloaded.taxel_pressure_pa.shape == (arts2[0].episode.T, 1024)


def test_drake_hydroelastic_calibration_passes_8pct_emd_gate():
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)
    calib = DrakeHydroelasticCalibrationHarness(s2.robot, cfg.simulator.compliant_tactile).run_calibration()
    assert calib.num_canonical_grasps == 50
    assert calib.passed_gate
    assert calib.mean_relative_emd <= 0.08
