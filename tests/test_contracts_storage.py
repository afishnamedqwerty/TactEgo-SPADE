"""Tests for PipelineConfig, Canonical Data Contracts, Zarr v3 + Parquet Storage, and Math Primitives."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tactile_spade.config import load_config
from tactile_spade.contracts import HumanTactileEpisode
from tactile_spade.math_utils import (
    AnalyticObjectSDF,
    chamfer_distance_torch,
    sinkhorn_divergence_w2,
    smooth_se3_trajectory,
    so3_exp,
    so3_log,
)
from tactile_spade.stage1 import Stage1IngestionPipeline, generate_synthetic_egocentric_stream
from tactile_spade.storage import TactileZarrParquetStore


def test_default_pipeline_config_loads_and_matches_spec():
    cfg = load_config()
    assert cfg.robot.num_total_dof == 22
    assert cfg.robot.num_finger_dof == 16
    assert cfg.robot.num_wrist_dof == 6
    assert cfg.robot.num_taxels == 1024
    assert cfg.stage1.mano_num_verts == 778
    assert cfg.stage1.object_num_verts == 2048
    assert cfg.stage1.uv_map_size == 128
    assert cfg.stage1.irm_iterations == 3
    assert cfg.stage1.irm_hidden_dim == 512
    assert cfg.stage1.irm_num_heads == 4
    assert cfg.stage3.audit_gate.min_mask_iou == pytest.approx(0.90)
    assert cfg.stage3.audit_gate.min_reason_score == pytest.approx(0.85)
    assert cfg.stage4.feasibility_threshold == pytest.approx(0.75)


def test_se3_lie_algebra_and_spline_smoothing():
    omega = np.array([0.3, -0.5, 0.2], dtype=np.float64)
    R = so3_exp(omega)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
    omega_rec = so3_log(R)
    assert np.allclose(omega, omega_rec, atol=1e-6)

    T = 25
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()
    rng = np.random.default_rng(0)
    for t in range(T):
        poses[t, :3, :3] = so3_exp(np.array([0.0, 0.0, 0.02 * t]) + rng.normal(0, 0.02, 3)).astype(np.float32)
        poses[t, :3, 3] = np.array([0.01 * t, 0.0, 0.4]) + rng.normal(0, 0.005, 3)

    smooth = smooth_se3_trajectory(poses, window_length=7, polyorder=2)
    raw_jitter = np.mean(np.linalg.norm(np.diff(poses[:, :3, 3], n=2, axis=0), axis=-1))
    smooth_jitter = np.mean(np.linalg.norm(np.diff(smooth[:, :3, 3], n=2, axis=0), axis=-1))
    assert smooth_jitter < raw_jitter * 0.6


def test_sinkhorn_divergence_and_chamfer_zero_on_identical():
    pts = np.linspace(0.0, 1.0, 16)
    C = (pts[:, None] - pts[None, :]) ** 2
    p = np.exp(-((pts - 0.3) ** 2) / 0.05)
    q = np.exp(-((pts - 0.7) ** 2) / 0.05)
    assert sinkhorn_divergence_w2(p, p, C) == pytest.approx(0.0, abs=1e-5)
    assert sinkhorn_divergence_w2(p, q, C) > 0.05

    a = torch.randn(4, 8, 3)
    mask = torch.ones(4, 8, dtype=torch.bool)
    cd_same = chamfer_distance_torch(a, a, mask)
    assert float(cd_same.max().item()) < 1e-6


def test_analytic_sdf_np_and_torch_consistency():
    sdf = AnalyticObjectSDF("cylinder", (0.035, 0.035, 0.10))
    pts = np.array([[0.035, 0.0, 0.0], [0.025, 0.0, 0.0], [0.055, 0.0, 0.0]], dtype=np.float32)
    T_obj = np.eye(4, dtype=np.float32)
    s_np, g_np = sdf.sdf_and_grad_world_np(pts, T_obj)
    assert s_np[0] == pytest.approx(0.0, abs=1e-4)
    assert s_np[1] == pytest.approx(-0.010, abs=1e-4)
    assert s_np[2] == pytest.approx(0.020, abs=1e-4)

    s_t, g_t = sdf.sdf_and_grad_world_torch(
        torch.from_numpy(pts).unsqueeze(0),
        torch.zeros(1, 3),
        torch.eye(3).unsqueeze(0),
    )
    assert np.allclose(s_t[0].numpy(), s_np, atol=1e-5)
    assert np.allclose(g_t[0].numpy(), g_np, atol=1e-5)


def test_zero_raw_newton_invariant_and_zarr_parquet_roundtrip(tmp_path):
    cfg = load_config()
    store = TactileZarrParquetStore(tmp_path / "store")
    pipe = Stage1IngestionPipeline(cfg, store=store)
    stream = generate_synthetic_egocentric_stream(num_frames=24)
    arts, _ = pipe.ingest_streams([stream])
    ep = arts[0].episode
    assert arts[0].gate.passed

    reloaded = store.load_human_episode(ep.episode_id)
    assert reloaded.T == ep.T
    assert np.allclose(reloaded.hand_force_mag_rel, ep.hand_force_mag_rel, atol=1e-6)
    manifest = store.list_manifest("human")
    assert len(manifest) == 1 and manifest[0]["episode_id"] == ep.episode_id

    # Violating Zero Raw Newton Ingestion (> 1.0) must fail validation
    bad = HumanTactileEpisode(**{**ep.__dict__, "hand_force_mag_rel": ep.hand_force_mag_rel * 15.0 + 2.0})
    with pytest.raises(ValueError, match="scale-normalized"):
        bad.validate()
