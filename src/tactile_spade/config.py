"""Declarative PipelineConfig schema and YAML loader for Tactile-SPADE."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import yaml
from pydantic import BaseModel, Field


class RobotConfig(BaseModel):
    name: str = "allegro_hand_v4_tactile"
    urdf_path: str = "assets/urdf/allegro_hand_v4_tactile.urdf"
    num_wrist_dof: int = 6
    num_finger_dof: int = 16
    num_total_dof: int = 22
    num_tactile_pads: int = 16
    pad_grid_h: int = 8
    pad_grid_w: int = 8
    num_taxels: int = 1024
    max_contacts: int = 32
    sim_dt: float = 1.0 / 120.0
    control_hz: float = 30.0
    tactile_hz: float = 240.0


class CompliantTactileConfig(BaseModel):
    youngs_modulus_eff: float = 1.8e5
    damping_alpha: float = 0.25
    shear_stiffness_kt: float = 6.0e4
    friction_mu_default: float = 0.55
    epsilon_vel: float = 1.0e-4
    dr_youngs_scale: Tuple[float, float] = (0.5, 2.0)
    dr_damping_scale: Tuple[float, float] = (0.6, 1.5)
    dr_taxel_noise_std_pa: float = 150.0
    dr_crosstalk_sigma: Tuple[float, float] = (0.5, 2.0)
    dr_dead_taxel_prob: float = 0.10


class SimulatorConfig(BaseModel):
    backend: str = "isaac_lab_compat"
    offline_qa_backend: str = "drake_hydroelastic"
    num_envs_eval: int = 256
    num_envs_train: int = 4096
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    compliant_tactile: CompliantTactileConfig = Field(default_factory=CompliantTactileConfig)


class Stage1FusionConfig(BaseModel):
    planarity_radius_m: float = 0.015
    curvature_sigma: float = 18.0
    gamma_ep_weight: float = 0.65
    beta_ep_logit: float = 2.2
    ep_contact_threshold: float = 0.15
    sdf_proximity_band_m: float = 0.008
    hysteresis_on: float = 0.60
    hysteresis_off: float = 0.35
    savgol_window: int = 7
    savgol_polyorder: int = 2


class Stage1GateConfig(BaseModel):
    max_reproj_err_px: float = 6.0
    max_interpenetration_cm3: float = 2.0
    max_temporal_jitter_m: float = 0.025


class Stage1Config(BaseModel):
    fps: float = 30.0
    hoi_sample_hz: float = 5.0
    clip_pad_sec: float = 0.5
    min_clip_sec: float = 2.0
    max_clip_sec: float = 8.0
    min_laplacian_var: float = 35.0
    max_hand_occlusion: float = 0.70
    object_num_verts: int = 2048
    mano_num_verts: int = 778
    uv_map_size: int = 128
    palm_width_prior_m: float = 0.085
    irm_iterations: int = 3
    irm_hidden_dim: int = 512
    irm_num_heads: int = 4
    fusion: Stage1FusionConfig = Field(default_factory=Stage1FusionConfig)
    gate: Stage1GateConfig = Field(default_factory=Stage1GateConfig)


class Stage2SQPConfig(BaseModel):
    horizon: int = 10
    w_wrench: float = 20.0
    w_patch: float = 50.0
    w_press: float = 10.0
    w_kin: float = 1.0
    w_smooth: float = 0.5
    w_tau: float = 0.05
    epsilon_comp_m: float = 0.002
    self_collision_min_m: float = 0.002
    friction_cone_facets: int = 8
    sinkhorn_eps: float = 0.05
    sinkhorn_iters: int = 25
    kp_impedance: float = 18.0
    kd_impedance: float = 1.8
    mass_hypotheses_kg: List[float] = Field(default_factory=lambda: [0.08, 0.20, 0.45, 0.85])
    mu_hypotheses: List[float] = Field(default_factory=lambda: [0.35, 0.55, 0.80])


class Stage2GateConfig(BaseModel):
    max_pos_err_m: float = 0.015
    max_rot_err_deg: float = 10.0
    min_contact_duration_ratio: float = 0.90
    max_penetration_m: float = 0.006
    max_torque_sat_ms: float = 100.0


class Stage2Config(BaseModel):
    sqp: Stage2SQPConfig = Field(default_factory=Stage2SQPConfig)
    gate: Stage2GateConfig = Field(default_factory=Stage2GateConfig)


class Stage3AuditGateConfig(BaseModel):
    min_mask_iou: float = 0.90
    min_reason_score: float = 0.85


class Stage3Config(BaseModel):
    cosmos_transfer_model: str = "nvidia/Cosmos-Transfer2.5-2B/robot-multiview-control"
    cosmos_predict_model: str = "nvidia/Cosmos-Predict2.5-2B"
    cosmos_reason_model: str = "nvidia/Cosmos-Reason2-7B"
    render_fps: int = 16
    render_height: int = 480
    render_width: int = 832
    control_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "depth": 0.85,
            "segmentation": 0.90,
            "edge": 0.70,
            "vis_blur": 0.25,
        }
    )
    audit_gate: Stage3AuditGateConfig = Field(default_factory=Stage3AuditGateConfig)


class VerifierWeightsConfig(BaseModel):
    gamma: float = 0.99
    lambda_frag: float = 0.15
    lambda_slip: float = 0.50
    alpha_q: float = 1.0
    alpha_p: float = 0.20
    alpha_c: float = 2.0
    alpha_f: float = 0.50


class StudentLossWeightsConfig(BaseModel):
    lambda_q: float = 1.0
    lambda_p: float = 0.5
    lambda_c: float = 1.0
    lambda_f: float = 1.0


class Stage4Config(BaseModel):
    num_iterations: int = 5
    ed_group_size: int = 8
    candidates_per_iter: int = 64
    admit_top_b: int = 16
    rollouts_per_env: int = 256
    cosmos_vis_per_env: int = 100
    feasibility_threshold: float = 0.75
    tactile_err_amplifier: float = 0.50
    dedup_lambda: float = 0.25
    grpo_clip_eps: float = 0.20
    grpo_kl_beta: float = 0.04
    probing_window_sec: float = 0.75
    probing_force_ceiling_n: float = 2.0
    observability_min_r2: float = 0.35
    replay_frontier_ratio: float = 0.70
    verifier_weights: VerifierWeightsConfig = Field(default_factory=VerifierWeightsConfig)
    student_loss_weights: StudentLossWeightsConfig = Field(default_factory=StudentLossWeightsConfig)


class StorageConfig(BaseModel):
    root_dir: str = "data/tactile_spade_store"
    zarr_chunk_t: int = 64
    compression: str = "blosc"


class ComputeConfig(BaseModel):
    physics_pool_fraction: float = 0.40
    cosmos_pool_fraction: float = 0.35
    designer_policy_pool_fraction: float = 0.25
    ray_enabled: bool = False


class PipelineConfig(BaseModel):
    project_name: str = "tactile-spade"
    version: str = "1.0"
    seed: int = 42
    device: str = "auto"
    robot: RobotConfig = Field(default_factory=RobotConfig)
    simulator: SimulatorConfig = Field(default_factory=SimulatorConfig)
    stage1: Stage1Config = Field(default_factory=Stage1Config)
    stage2: Stage2Config = Field(default_factory=Stage2Config)
    stage3: Stage3Config = Field(default_factory=Stage3Config)
    stage4: Stage4Config = Field(default_factory=Stage4Config)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def resolve_path(self, rel_or_abs: str, base_dir: Path | None = None) -> Path:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return p
        root = base_dir if base_dir is not None else Path.cwd()
        return (root / p).resolve()


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Load declarative PipelineConfig from a YAML manifest."""
    if path is None:
        default_path = Path(__file__).resolve().parents[2] / "configs" / "default_pipeline.yaml"
        if default_path.exists():
            path = default_path
        else:
            return PipelineConfig()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return PipelineConfig.model_validate(raw)
