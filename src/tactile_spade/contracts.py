"""Canonical Data Contracts & Tensor Schemas (Section 2 of spec.md)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class HumanTactileEpisode:
    """Output of Stage 1: Temporally smoothed, fused EgoPressure + EgoPHI clip."""

    episode_id: str
    fps: float                                   # Normalized to 30.0 Hz
    T: int                                       # Sequence length (frames)
    intrinsics_K: np.ndarray                     # (3, 3) float32 camera intrinsics
    cam_T_world: np.ndarray                      # (T, 4, 4) float32 SLAM/VIO camera extrinsics

    # Human hand geometry (MANO topology: V_H = 778 vertices per hand)
    hand_valid: np.ndarray                       # (T, 2) bool [left, right]
    mano_pose: np.ndarray                        # (T, 2, 48) float32 axis-angle
    mano_betas: np.ndarray                       # (2, 10) float32 shape params
    mano_trans: np.ndarray                       # (T, 2, 3) float32 root translation
    hand_verts_cam: np.ndarray                   # (T, 2, 778, 3) float32

    # Recovered 3D object geometry & articulated state
    object_asset_uri: str                        # Path to watertight USD/URDF/OBJ mesh
    object_is_articulated: bool
    object_dof_q: Optional[np.ndarray]           # (T, D_obj) float32 joint state if articulated
    object_T_cam: np.ndarray                     # (T, 4, 4) float32 6D pose in camera frame
    object_verts_cam: np.ndarray                 # (T, V_O, 3) float32 (resampled V_O = 2048)

    # Fused tactile estimates (EgoPressure UV + EgoPHI 3D contact/force)
    uv_pressure_map: np.ndarray                  # (T, 2, 128, 128) float32 canonical right-hand UV
    hand_contact_prob: np.ndarray                # (T, 2, 778) float32 in [0, 1]
    hand_force_dir_cam: np.ndarray               # (T, 2, 778, 3) float32 unit vectors
    hand_force_mag_rel: np.ndarray               # (T, 2, 778) float32 scale-normalized [0, 1]
    obj_contact_prob: np.ndarray                 # (T, V_O) float32 in [0, 1]
    obj_force_vec_rel: np.ndarray                # (T, V_O, 3) float32 scale-normalized force field
    fusion_confidence: np.ndarray                # (T,) float32 composite quality score

    # Verification gate diagnostics
    reproj_err_px: float = 0.0
    interpenetration_cm3: float = 0.0
    temporal_jitter_m: float = 0.0

    def validate(self) -> None:
        """Strictly validate tensor shapes, dtypes, and normalized invariants."""
        T = self.T
        if T <= 0:
            raise ValueError(f"Episode T must be positive, got {T}")
        assert self.intrinsics_K.shape == (3, 3), f"intrinsics_K shape {self.intrinsics_K.shape}"
        assert self.cam_T_world.shape == (T, 4, 4), f"cam_T_world shape {self.cam_T_world.shape}"
        assert self.hand_valid.shape == (T, 2), f"hand_valid shape {self.hand_valid.shape}"
        assert self.mano_pose.shape == (T, 2, 48), f"mano_pose shape {self.mano_pose.shape}"
        assert self.mano_betas.shape == (2, 10), f"mano_betas shape {self.mano_betas.shape}"
        assert self.mano_trans.shape == (T, 2, 3), f"mano_trans shape {self.mano_trans.shape}"
        assert self.hand_verts_cam.shape == (T, 2, 778, 3), f"hand_verts_cam shape {self.hand_verts_cam.shape}"
        assert self.object_T_cam.shape == (T, 4, 4), f"object_T_cam shape {self.object_T_cam.shape}"
        assert self.object_verts_cam.ndim == 3 and self.object_verts_cam.shape[0] == T and self.object_verts_cam.shape[2] == 3
        v_o = self.object_verts_cam.shape[1]
        if self.object_is_articulated and self.object_dof_q is not None:
            assert self.object_dof_q.ndim == 2 and self.object_dof_q.shape[0] == T
        assert self.uv_pressure_map.shape == (T, 2, 128, 128)
        assert self.hand_contact_prob.shape == (T, 2, 778)
        assert self.hand_force_dir_cam.shape == (T, 2, 778, 3)
        assert self.hand_force_mag_rel.shape == (T, 2, 778)
        assert self.obj_contact_prob.shape == (T, v_o)
        assert self.obj_force_vec_rel.shape == (T, v_o, 3)
        assert self.fusion_confidence.shape == (T,)

        # Section 7.1 invariant: Zero Raw Newton Ingestion -> unitless relative [0, 1]
        if float(np.max(self.hand_force_mag_rel)) > 1.0 + 1e-4 or float(np.min(self.hand_force_mag_rel)) < -1e-4:
            raise ValueError("hand_force_mag_rel must be scale-normalized in [0, 1]")
        if float(np.max(self.hand_contact_prob)) > 1.0 + 1e-4 or float(np.min(self.hand_contact_prob)) < -1e-4:
            raise ValueError("hand_contact_prob must be in [0, 1]")


@dataclass
class VerifiedRobotEpisode:
    """Output of Stage 2: Physics-verified URDF trajectory with absolute SI forces."""

    episode_id: str
    source_human_id: str
    urdf_hash: str                               # SHA-256 of target robot URDF + taxel spec
    joint_names: List[str]                       # Canonical URDF active joint ordering (N_q)
    sim_dt: float                                # e.g., 1/120 s (control logged at 30 Hz)
    T: int

    # Kinodynamic robot trajectory
    wrist_T_world: np.ndarray                    # (T, 4, 4) float32
    q: np.ndarray                                # (T, N_q) float32 joint positions
    qd: np.ndarray                               # (T, N_q) float32 joint velocities
    tau: np.ndarray                              # (T, N_q) float32 joint torques (N*m)

    # Ground-truth simulated tactile signals (SI units, compliant contact model)
    taxel_pressure_pa: np.ndarray                # (T, N_tax) float32 Pascals per taxel
    canonical_pressure_img: np.ndarray           # (T, C_pad, H_p, W_p) float32 2D pad grid
    contact_points_world: np.ndarray             # (T, K_max, 3) float32 active 3D contacts
    contact_normals_world: np.ndarray            # (T, K_max, 3) float32 unit surface normals
    contact_forces_world: np.ndarray             # (T, K_max, 3) float32 full 3D (normal + shear) N
    contact_link_ids: np.ndarray                 # (T, K_max) int16 (-1 for inactive slots)
    object_net_wrench_world: np.ndarray          # (T, 6) float32 [Fx, Fy, Fz, Mx, My, Mz]

    # Object state & verified physical parameters
    object_T_world: np.ndarray                   # (T, 4, 4) float32
    object_dof_q: Optional[np.ndarray]           # (T, D_obj) float32
    verified_physics: Dict[str, float]           # mass, mu_static, mu_dyn, stiffness_k, damping_c
    replay_pos_err_m: float                      # Max object translation error vs Stage 1
    replay_rot_err_rad: float                    # Max object orientation error vs Stage 1
    tactile_taxonomy_tags: List[str] = field(default_factory=list)

    def validate(self) -> None:
        """Validate Stage 2 tensor shapes and physical consistency invariants."""
        T = self.T
        n_q = len(self.joint_names)
        assert T > 0 and n_q > 0
        assert self.wrist_T_world.shape == (T, 4, 4)
        assert self.q.shape == (T, n_q)
        assert self.qd.shape == (T, n_q)
        assert self.tau.shape == (T, n_q)
        assert self.taxel_pressure_pa.ndim == 2 and self.taxel_pressure_pa.shape[0] == T
        assert float(np.min(self.taxel_pressure_pa)) >= -1e-3, "Pressure must be non-negative (Pa)"
        assert self.canonical_pressure_img.ndim == 4 and self.canonical_pressure_img.shape[0] == T
        k_max = self.contact_points_world.shape[1]
        assert self.contact_points_world.shape == (T, k_max, 3)
        assert self.contact_normals_world.shape == (T, k_max, 3)
        assert self.contact_forces_world.shape == (T, k_max, 3)
        assert self.contact_link_ids.shape == (T, k_max)
        assert self.object_net_wrench_world.shape == (T, 6)
        assert self.object_T_world.shape == (T, 4, 4)
        if self.object_dof_q is not None:
            assert self.object_dof_q.ndim == 2 and self.object_dof_q.shape[0] == T


@dataclass
class CosmosVisuoTactileClip:
    """Output of Stage 3: Photorealistic Cosmos-Transfer clip paired with exact GT tactile labels."""

    clip_id: str
    source_robot_episode_id: str
    fps: float
    T: int
    photoreal_rgb: np.ndarray                    # (T, H, W, 3) uint8
    sim_depth: np.ndarray                        # (T, H, W) float32 in [0, 1]
    sim_seg: np.ndarray                          # (T, H, W) uint8 instance seg mask
    sim_edge: np.ndarray                         # (T, H, W) uint8 edge map
    prompt: str
    negative_prompt: str
    controlnet_spec: Dict[str, object]
    mask_iou_score: float
    cosmos_reason_score: float
    passed_audit: bool
    domain_tags: List[str] = field(default_factory=list)
