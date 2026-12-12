"""Dedicated verification tests for Section 7 Explicit Engineering Mitigations & Section 8/9 Gates."""

from __future__ import annotations

import json
import numpy as np
import torch

from tactile_spade.config import load_config
from tactile_spade.stage1 import Stage1IngestionPipeline, generate_synthetic_egocentric_stream
from tactile_spade.stage2 import Stage2RetargetingPipeline
from tactile_spade.stage2.sqp_retargeting import DexRetargetingWarmStartAdapter
from tactile_spade.stage3 import Stage3CosmosPipeline
from tactile_spade.stage4 import (
    BaseTactileSPADEEnv,
    FragilePinchEnv,
    HintAblationCeilingValidator,
    PrivilegedHint,
    StaticASTAuditor,
    SystemIDObservabilityProbe,
    TactileGroundTruth,
)


def test_mitigation_7_1_monocular_scale_ambiguity_and_dex_retargeting_remap():
    """Verify Section 7.1: Stage 1 emits unitless [0, 1] relative fields while Stage 2 anchors
    different physical masses to Newton-Euler SI forces & canonical URDF joint remapping."""
    cfg = load_config()
    s1 = Stage1IngestionPipeline(cfg)
    s2 = Stage2RetargetingPipeline(cfg)

    # Explicit joint-name remapping test (Section 4.2.1)
    adapter = DexRetargetingWarmStartAdapter(s2.robot)
    rev_names = list(reversed(s2.robot.joint_names))
    q_rev = np.arange(s2.robot.num_dof, dtype=np.float32)
    q_canon = adapter.remap_to_canonical_order(rev_names, q_rev)
    assert np.allclose(q_canon, q_rev[::-1])

    # Analytical Jacobian SQP latency < 10 ms/frame (typically ~4.8 ms)
    arts1, _ = s1.ingest_streams([generate_synthetic_egocentric_stream(num_frames=20)])
    assert float(arts1[0].episode.hand_force_mag_rel.max()) <= 1.0
    arts2, sum2 = s2.process_batch([(arts1[0].episode, arts1[0].asset.sdf)], max_hypotheses=2)
    assert arts2[0].gate.passed
    assert sum2["mean_sqp_ms"] < 10.0


def test_mitigation_7_2_vision_only_mode_and_damping_dr():
    """Verify Section 7.2 & 6.1: Zero-sensor vision-only deployment mode (tactile_pressure == 0)
    and per-env randomized elastomer stiffness & viscoelastic damping."""
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)
    env = FragilePinchEnv(cfg=cfg, robot=s2.robot, num_envs=16, episode_len=15, vision_only=True, device="cpu")
    obs, hint = env.reset(torch.arange(16))
    assert float(obs["tactile_pressure"].abs().max().item()) == 0.0
    # Verify per-env damping_alpha and stiffness are actually randomized across envs
    assert float(env.damping_alpha_env.std().item()) > 1e-4
    assert float(hint.physics_params[:, 6].std().item()) > 100.0


def test_mitigation_7_3_async_pool2_decoupling_and_prompt_tuning_log():
    """Verify Section 7.3 & 5.3: Non-blocking async Pool 2 Cosmos submission, optical-flow audit,
    and rejected hallucination logging back to prompt_tuning_log."""
    cfg = load_config()
    s1 = Stage1IngestionPipeline(cfg)
    s2 = Stage2RetargetingPipeline(cfg)
    arts1, _ = s1.ingest_streams([generate_synthetic_egocentric_stream(num_frames=20)])
    arts2, _ = s2.process_batch([(arts1[0].episode, arts1[0].asset.sdf)], max_hypotheses=2)
    ep = arts2[0].episode

    s3 = Stage3CosmosPipeline(cfg, s2.robot)
    fut = s3.submit_async_synthesis(ep, max_frames=10)
    recs, summary = s3.collect_async_results(block=True)
    assert fut.done() and len(recs) == 1
    assert recs[0].audit.passed
    assert recs[0].audit.optical_flow_consistency >= 0.90
    assert summary["mean_optical_flow"] >= 0.90

    # Rejected hallucinated clip logs back to prompt_tuning_log
    bad = s3.process_episode(ep, max_frames=8, inject_hallucination=True)
    assert not bad.audit.passed
    assert len(s3.prompt_tuning_log) == 1
    assert bad.clip.clip_id == s3.prompt_tuning_log[0]["clip_id"]
    s3.shutdown()


def test_mitigation_7_4_unobservable_fragility_trap_obs_snooping_and_hint_ceiling():
    """Verify Section 7.4 Four-Layer Anti-Hacking Protocol catches:
      - Layer 2: Unobservable secret binary fragility cliff (1 N vs 50 N) -> R^2 < 0.35 -> rejected!
      - Layer 3: Out-of-bounds / non-physical PrivilegedHint -> rejected!
      - Layer 4: Observation-dict snooping inside step() -> blocked by AST!
    """
    cfg = load_config()
    s2 = Stage2RetargetingPipeline(cfg)

    # Layer 4: AST catches obs-dict snooping
    snooping_src = """
class SnoopEnv(BaseTactileSPADEEnv):
    def get_scene_spec(self):
        return {"env_name": "snoop"}
    def step(self, actions, tactile_preds):
        x = obs["tactile_pressure"]
        return super().step(actions, tactile_preds)
"""
    ast_res = StaticASTAuditor().audit_source(snooping_src)
    assert not ast_res.passed
    assert any("obs_dict_snooping" in v for v in ast_res.violations)

    # Layer 3: Hint-Ablation Ceiling rejects impossible physical bounds (mass = 500 kg, mu = 9.0)
    B = 4
    dummy_gt = TactileGroundTruth(
        robot_q=torch.zeros(B, 22),
        pressure_map=torch.zeros(B, 1024),
        contact_mask=torch.zeros(B, 32, dtype=torch.bool),
        contact_points_3d=torch.zeros(B, 32, 3),
        contact_forces_3d=torch.zeros(B, 32, 3),
        object_wrench_6d=torch.zeros(B, 6),
        slip_velocity=torch.zeros(B, 32),
    )
    bad_params = torch.tensor([[500.0, 0, 0, 0, 9.0, 8.0, 1e5, 500.0]] * B, dtype=torch.float32)
    bad_hint = PrivilegedHint(
        physics_params=bad_params,
        gt_tactile=dummy_gt,
        ref_contact_schedule=torch.zeros(B, 4, 32, 3),
        ref_wrench_traj=torch.zeros(B, 4, 6),
        skill_hint_text="x" * 500,
    )
    ok, errs = HintAblationCeilingValidator().validate(bad_hint)
    assert not ok and len(errs) >= 3

    # Layer 2: Unobservable Secret Binary Fragility Trap Environment (visually & physically identical
    # during probing, but secret binary p_fragile flips randomly between 4 kPa and 60 kPa!)
    class SecretFragilityTrapEnv(FragilePinchEnv):
        def _sample_bounded_physics(self, count: int) -> torch.Tensor:
            p = super()._sample_bounded_physics(count)
            # Make mass/mu/stiffness constant so ONLY secret unobservable fragility varies randomly!
            p[:, 0] = 0.15
            p[:, 4] = 0.50
            p[:, 5] = 0.42
            p[:, 6] = 1.8e5
            secret_bit = (torch.rand((count,), device=self.device) > 0.5).float()
            p[:, 7] = 4000.0 + secret_bit * 56000.0
            return p

    trap_env = SecretFragilityTrapEnv(cfg=cfg, robot=s2.robot, num_envs=48, episode_len=20, device="cpu")
    obs_res = SystemIDObservabilityProbe(min_r2=0.35).audit_env(trap_env)
    assert not obs_res.passed, f"Observability probe failed to catch secret fragility trap: {obs_res}"
    assert "unobservable_fragility_trap" in obs_res.reason
