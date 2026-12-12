"""Tests for Stage 4: TactileSPADEEnv, Anti-Hacking Protocol, Dual Policies, GRPO ED & Closed-Loop."""

from __future__ import annotations

import numpy as np
import torch

from tactile_spade.config import load_config
from tactile_spade.eval import TelemetryDashboard, compute_tactile_estimation_fidelity
from tactile_spade.stage2 import Stage2RetargetingPipeline
from tactile_spade.stage3 import Stage3CosmosPipeline
from tactile_spade.stage4 import (
    CANONICAL_BENCHMARK_ENVS,
    FragilePinchEnv,
    StaticASTAuditor,
    TactileSPADEOrchestrator,
    TactileStudentPolicy,
    run_four_layer_anti_hacking_audit,
)


def test_canonical_5_envs_and_active_perception_probing_budget():
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)
    assert len(CANONICAL_BENCHMARK_ENVS) == 5

    for name, cls in CANONICAL_BENCHMARK_ENVS.items():
        env = cls(cfg=cfg, robot=s2.robot, num_envs=8, episode_len=20, device="cpu")
        obs, hint = env.reset(torch.arange(8))
        assert env.probing_active.all(), f"{name} did not activate probing budget on reset"
        assert hint.physics_params.shape == (8, 8)
        assert obs["tactile_pressure"].shape == (8, 1024)

        # Zero action during probing budget should incur ZERO fragility violation
        _, _, r, _, _, metrics = env.step(torch.zeros(8, 22), {})
        assert torch.isfinite(r).all()
        assert float(metrics["fragile_viol"].max().item()) == 0.0


def test_four_layer_anti_hacking_blocks_reward_hacking_and_passes_valid_env():
    auditor = StaticASTAuditor()

    # Hacked env 1: branches on is_hinted
    hacked_branch = """
class HackedEnv(BaseTactileSPADEEnv):
    def get_scene_spec(self):
        return {"env_name": "hacked"}
    def step(self, actions, tactile_preds):
        if is_hinted:
            return None
"""
    res1 = auditor.audit_source(hacked_branch)
    assert not res1.passed
    assert any("is_hinted" in v for v in res1.violations)

    # Hacked env 2: mid-episode physics teleport inside step()
    hacked_teleport = """
class TeleportEnv(BaseTactileSPADEEnv):
    def get_scene_spec(self):
        return {"env_name": "teleport"}
    def step(self, actions, tactile_preds):
        self.physics_params[:, 4] = 0.01
        return super().step(actions, tactile_preds)
"""
    res2 = auditor.audit_source(hacked_teleport)
    assert not res2.passed
    assert any("mid_episode_physics_mutation" in v for v in res2.violations)

    # Hacked env 3: forbidden import
    res3 = auditor.audit_source("import os\nclass X(BaseTactileSPADEEnv): pass\n")
    assert not res3.passed

    # Clean canonical env passes all 4 layers including System-ID Observability Probe
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)
    env = FragilePinchEnv(cfg=cfg, robot=s2.robot, num_envs=40, episode_len=25, device="cpu")
    clean_src = "class FragilePinchEnv(BaseTactileSPADEEnv):\n    def get_scene_spec(self): return {}\n"
    report = run_four_layer_anti_hacking_audit(clean_src, env, min_r2=0.35)
    assert report.passed, f"Clean env failed 4-layer anti-hacking audit: {report}"


def test_student_multitask_loss_and_closed_loop_coevolution():
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)
    s3 = Stage3CosmosPipeline(cfg, s2.robot)
    orch = TactileSPADEOrchestrator(cfg, s2.robot, s3, device="cpu")

    # Measure initial student performance before co-evolution
    _, succ_before, force_mae_before = orch.evaluate_heldout_benchmarks(num_envs=16, horizon=18)

    # Run 3 closed-loop SPADE co-evolution iterations
    reports = orch.run_closed_loop(
        num_iterations=3,
        group_size=4,
        admit_top_b=2,
        num_eval_envs=24,
        eval_horizon=18,
        student_grad_steps=30,
        cosmos_clips_per_iter=1,
    )
    assert len(reports) == 3
    assert all(r.compile_pass_rate == 1.0 for r in reports)
    assert all(r.feasibility_pass_rate >= 0.5 for r in reports)
    assert len(orch.memory) == 12
    assert orch.memory.diversity_entropy() > 0.5

    # Student loss should decrease or benchmark accuracy/force MAE should improve over iterations
    _, succ_after, force_mae_after = orch.evaluate_heldout_benchmarks(num_envs=16, horizon=18)
    assert force_mae_after < force_mae_before or succ_after >= succ_before

    # Telemetry dashboard & Section 9 KPI calculation
    dash = TelemetryDashboard()
    dash.record_spade_iterations(reports)
    md = dash.render_markdown()
    assert "Tactile-SPADE Telemetry Dashboard" in md

    # Group 2 Tactile Estimation Fidelity KPI unit check
    N = 10
    kpis = compute_tactile_estimation_fidelity(
        pred_q=np.zeros((N, 22), dtype=np.float32),
        gt_q=np.full((N, 22), 0.05, dtype=np.float32),
        pred_joint_pos=np.zeros((N, 16, 3), dtype=np.float32),
        gt_joint_pos=np.full((N, 16, 3), 0.004, dtype=np.float32),
        pred_pressure_pa=np.full((N, 1024), 5000.0, dtype=np.float32),
        gt_pressure_pa=np.full((N, 1024), 5500.0, dtype=np.float32),
        pred_contact_mask=np.ones((N, 8), dtype=np.bool_),
        gt_contact_mask=np.ones((N, 8), dtype=np.bool_),
        pred_contact_pts=np.zeros((N, 8, 3), dtype=np.float32),
        gt_contact_pts=np.full((N, 8, 3), 0.002, dtype=np.float32),
        pred_forces_3d=np.tile(np.array([0.0, 0.0, 2.0], dtype=np.float32), (N, 8, 1)),
        gt_forces_3d=np.tile(np.array([0.0, 0.0, 2.2], dtype=np.float32), (N, 8, 1)),
        pred_wrench_6d=np.zeros((N, 6), dtype=np.float32),
        gt_wrench_6d=np.full((N, 6), 0.1, dtype=np.float32),
    )
    assert kpis.contact_f1 == 1.0
    assert kpis.force_angle_err_deg < 1.0
    assert kpis.force_mag_mae_n < 0.25
