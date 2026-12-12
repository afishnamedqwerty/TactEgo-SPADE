"""Stage 1.4: Geometry-Gated Dual-Prior Fusion, Spatiotemporal Smoothing, and Stage 1 Hard Gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np

from tactile_spade.config import Stage1Config
from tactile_spade.contracts import HumanTactileEpisode
from tactile_spade.math_utils import (
    estimate_local_mean_curvature,
    smooth_array_savgol,
    smooth_se3_trajectory,
)
from tactile_spade.stage1.geometry_recovery import HaMeROutput, RecoveredObjectAsset
from tactile_spade.stage1.hoi_miner import MinedHOIClip
from tactile_spade.stage1.models import EgoPHIOutput, PressureFormerOutput


@dataclass
class Stage1GateResult:
    passed: bool
    reproj_err_px: float
    interpenetration_cm3: float
    temporal_jitter_m: float
    reason: str


def apply_contact_hysteresis(
    probs: np.ndarray,
    tau_on: float = 0.60,
    tau_off: float = 0.35,
) -> np.ndarray:
    """Apply temporal hysteresis thresholding across time axis 0 to remove single-frame chattering."""
    T = probs.shape[0]
    active = np.zeros_like(probs, dtype=np.bool_)
    state = probs[0] >= tau_on
    active[0] = state
    for t in range(1, T):
        turn_on = probs[t] >= tau_on
        stay_on = state & (probs[t] >= tau_off)
        state = turn_on | stay_on
        active[t] = state
    return active


class DualPriorTactileFusion:
    """Implements Section 3.2 geometry-gated EgoPHI + EgoPressure fusion & temporal continuity optimization."""

    def __init__(self, cfg: Stage1Config) -> None:
        self.cfg = cfg

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(p_clip / (1.0 - p_clip))

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))

    def fuse_and_smooth(
        self,
        clip: MinedHOIClip,
        hamer: HaMeROutput,
        asset: RecoveredObjectAsset,
        egophi: EgoPHIOutput,
        ep: PressureFormerOutput,
        object_dof_q: np.ndarray | None,
    ) -> Tuple[HumanTactileEpisode, Stage1GateResult]:
        fcfg = self.cfg.fusion
        T = clip.frames_rgb.shape[0]
        V_H = self.cfg.mano_num_verts
        V_O = asset.canonical_verts.shape[0]

        # 1. Spatiotemporal Smoothing of Hand Vertices & 6D Object Pose (SE(3) Lie-algebra spline)
        obj_T_smooth = smooth_se3_trajectory(
            egophi.refined_object_T_cam,
            window_length=fcfg.savgol_window,
            polyorder=fcfg.savgol_polyorder,
        )
        hand_verts_smooth = smooth_array_savgol(
            hamer.hand_verts_cam,
            window_length=fcfg.savgol_window,
            polyorder=fcfg.savgol_polyorder,
            axis=0,
        )
        mano_pose_smooth = smooth_array_savgol(
            hamer.mano_pose, window_length=fcfg.savgol_window, polyorder=fcfg.savgol_polyorder, axis=0
        )
        mano_trans_smooth = smooth_array_savgol(
            hamer.mano_trans, window_length=fcfg.savgol_window, polyorder=fcfg.savgol_polyorder, axis=0
        )

        # Compute temporal jitter metric before/after smoothing
        raw_accel = np.diff(hamer.hand_verts_cam[:, 1].mean(axis=1), n=2, axis=0)
        temporal_jitter_m = float(np.mean(np.linalg.norm(raw_accel, axis=-1))) if raw_accel.shape[0] > 0 else 0.0

        # 2. Scale Normalization (Section 3.2.2 & 7.1: 95th-percentile active force F_95 -> [0, 1])
        active_forces = egophi.hand_force_mag_raw[egophi.hand_contact_prob > 0.25]
        f95 = float(np.percentile(active_forces, 95)) if active_forces.size > 0 else 1.0
        f95 = max(f95, 1e-5)
        f_phi_norm = np.clip(egophi.hand_force_mag_raw / f95, 0.0, 1.0).astype(np.float32)

        ep_vals = ep.vertex_pressure[ep.vertex_pressure > 0.02]
        ep95 = float(np.percentile(ep_vals, 95)) if ep_vals.size > 0 else 1.0
        ep95 = max(ep95, 1e-5)
        p_ep_norm = np.clip(ep.vertex_pressure / ep95, 0.0, 1.0).astype(np.float32)

        # 3. Geometry-Gated Planarity Weight alpha_v & Ghost-Contact Suppression
        fused_c = np.zeros((T, 2, V_H), dtype=np.float32)
        fused_f = np.zeros((T, 2, V_H), dtype=np.float32)
        fusion_conf = np.zeros((T,), dtype=np.float32)
        obj_verts_cam = np.zeros((T, V_O, 3), dtype=np.float32)
        max_interpen_cm3 = 0.0

        # Precompute local curvature on canonical object template once (invariant under rigid SE(3)!)
        canonical_kappa = estimate_local_mean_curvature(
            asset.canonical_verts[::8], asset.canonical_verts, radius=fcfg.planarity_radius_m
        )
        obj_sub = asset.canonical_verts[::8]

        for t in range(T):
            R_o = obj_T_smooth[t, :3, :3]
            t_o = obj_T_smooth[t, :3, 3]
            obj_verts_cam[t] = (asset.canonical_verts @ R_o.T) + t_o[None, :]
            obj_sub_cam = (obj_sub @ R_o.T) + t_o[None, :]

            # Camera-visibility indicator based on clip occlusion level
            vis_flag = 1.0 if float(clip.hand_occlusion[t]) < 0.55 else 0.0
            frame_interpen_m3 = 0.0

            for h_idx in range(2):
                if not hamer.hand_valid[t, h_idx]:
                    continue
                verts = hand_verts_smooth[t, h_idx]
                sdf, _ = asset.sdf.sdf_and_grad_world_np(verts, obj_T_smooth[t])

                # Interpenetration volume estimate (approximate vertex patch area ~ 0.8 cm^2)
                neg_depth = np.maximum(0.0, -sdf)
                frame_interpen_m3 += float(np.sum(neg_depth) * 8e-5)

                # Nearest object patch curvature kappa(x_v)
                near_mask = sdf <= (fcfg.sdf_proximity_band_m * 2.0)
                alpha_v = np.zeros((V_H,), dtype=np.float32)
                if np.any(near_mask) and vis_flag > 0.0:
                    near_verts = verts[near_mask]
                    d_mat = np.linalg.norm(near_verts[:, None, :] - obj_sub_cam[None, :, :], axis=-1)
                    nearest_k = canonical_kappa[np.argmin(d_mat, axis=1)]
                    alpha_v[near_mask] = np.exp(
                        -(nearest_k ** 2) / (2.0 * (fcfg.curvature_sigma ** 2))
                    ).astype(np.float32)

                # Section 3.2 Eq: logit-space contact fusion & linear planarity-gated force fusion
                c_phi = egophi.hand_contact_prob[t, h_idx]
                p_ep = p_ep_norm[t, h_idx]
                ep_ind = (p_ep > fcfg.ep_contact_threshold).astype(np.float32) - 0.5
                c_f = self._sigmoid(self._logit(c_phi) + fcfg.beta_ep_logit * alpha_v * ep_ind)

                f_comb = (1.0 - fcfg.gamma_ep_weight * alpha_v) * f_phi_norm[t, h_idx] + (
                    fcfg.gamma_ep_weight * alpha_v
                ) * p_ep
                f_f = c_f * f_comb

                # Ghost-contact suppression: zero outside SDF proximity band (8 mm)
                ghost_band = sdf > fcfg.sdf_proximity_band_m
                # Contradicted planar visible ghost contacts (high alpha_v, zero EP pressure)
                planar_contradict = (alpha_v > 0.70) & (p_ep < 0.02)
                suppress = ghost_band | planar_contradict
                c_f[suppress] = 0.0
                f_f[suppress] = 0.0

                fused_c[t, h_idx] = np.clip(c_f, 0.0, 1.0)
                fused_f[t, h_idx] = np.clip(f_f, 0.0, 1.0)

            max_interpen_cm3 = max(max_interpen_cm3, frame_interpen_m3 * 1e6)
            fusion_conf[t] = float(
                np.clip(1.0 - 0.5 * clip.hand_occlusion[t] - 0.05 * max_interpen_cm3, 0.0, 1.0)
            )

        # 4. Temporal Hysteresis Thresholding (tau_on=0.60, tau_off=0.35) + Force Smoothing
        hyst_mask = apply_contact_hysteresis(
            fused_c, tau_on=fcfg.hysteresis_on, tau_off=fcfg.hysteresis_off
        )
        fused_c = np.where(hyst_mask, fused_c, fused_c * 0.15).astype(np.float32)
        fused_f = np.where(hyst_mask, fused_f, 0.0).astype(np.float32)
        fused_f = np.clip(
            smooth_array_savgol(fused_f, window_length=fcfg.savgol_window, polyorder=fcfg.savgol_polyorder, axis=0),
            0.0,
            1.0,
        ).astype(np.float32)

        # Normalize object-side force vectors to [0, 1] scale
        obj_f_mag = np.linalg.norm(egophi.obj_force_vec_raw, axis=-1)
        obj_f95 = float(np.percentile(obj_f_mag[obj_f_mag > 1e-4], 95)) if np.any(obj_f_mag > 1e-4) else 1.0
        obj_f_rel = (egophi.obj_force_vec_raw / max(obj_f95, 1e-5)).astype(np.float32)
        # Clamp norms <= 1.0
        norms = np.linalg.norm(obj_f_rel, axis=-1, keepdims=True)
        obj_f_rel = np.where(norms > 1.0, obj_f_rel / np.maximum(norms, 1e-6), obj_f_rel).astype(np.float32)

        # 5. Stage 1 Hard Verification Gate (Reprojection Residual <= 6 px, Interpenetration <= 2 cm^3, Jitter)
        reproj_err_px = self._compute_reprojection_residual_px(
            obj_verts_cam, clip.intrinsics_K, clip.object_masks
        )
        gcfg = self.cfg.gate
        passed = True
        reasons = []
        if reproj_err_px > gcfg.max_reproj_err_px:
            passed = False
            reasons.append(f"reproj_err_px={reproj_err_px:.2f} > {gcfg.max_reproj_err_px}")
        if max_interpen_cm3 > gcfg.max_interpenetration_cm3:
            passed = False
            reasons.append(f"interpen_cm3={max_interpen_cm3:.2f} > {gcfg.max_interpenetration_cm3}")
        if temporal_jitter_m > gcfg.max_temporal_jitter_m:
            passed = False
            reasons.append(f"jitter_m={temporal_jitter_m:.4f} > {gcfg.max_temporal_jitter_m}")

        episode = HumanTactileEpisode(
            episode_id=f"human_{clip.clip_id}",
            fps=float(clip.fps),
            T=T,
            intrinsics_K=clip.intrinsics_K.astype(np.float32),
            cam_T_world=clip.cam_T_world.astype(np.float32),
            hand_valid=hamer.hand_valid.astype(np.bool_),
            mano_pose=mano_pose_smooth.astype(np.float32),
            mano_betas=hamer.mano_betas.astype(np.float32),
            mano_trans=mano_trans_smooth.astype(np.float32),
            hand_verts_cam=hand_verts_smooth.astype(np.float32),
            object_asset_uri=asset.asset_uri,
            object_is_articulated=asset.is_articulated,
            object_dof_q=object_dof_q,
            object_T_cam=obj_T_smooth.astype(np.float32),
            object_verts_cam=obj_verts_cam.astype(np.float32),
            uv_pressure_map=ep.uv_pressure_map.astype(np.float32),
            hand_contact_prob=fused_c,
            hand_force_dir_cam=egophi.hand_force_dir_cam.astype(np.float32),
            hand_force_mag_rel=fused_f,
            obj_contact_prob=np.clip(egophi.obj_contact_prob, 0.0, 1.0).astype(np.float32),
            obj_force_vec_rel=obj_f_rel,
            fusion_confidence=fusion_conf,
            reproj_err_px=reproj_err_px,
            interpenetration_cm3=max_interpen_cm3,
            temporal_jitter_m=temporal_jitter_m,
        )
        episode.validate()

        gate = Stage1GateResult(
            passed=passed,
            reproj_err_px=reproj_err_px,
            interpenetration_cm3=max_interpen_cm3,
            temporal_jitter_m=temporal_jitter_m,
            reason="ok" if passed else "; ".join(reasons),
        )
        return episode, gate

    @staticmethod
    def _compute_reprojection_residual_px(
        obj_verts_cam: np.ndarray,
        K: np.ndarray,
        object_masks: np.ndarray,
    ) -> float:
        """Compute mean centroid reprojection error (pixels) between projected 3D object & 2D mask."""
        T, H, W = object_masks.shape
        errs = []
        for t in range(0, T, max(1, T // 10)):
            ys, xs = np.where(object_masks[t])
            if ys.size < 4:
                continue
            mask_cx, mask_cy = float(np.mean(xs)), float(np.mean(ys))
            pts = obj_verts_cam[t]
            z = np.maximum(pts[:, 2], 1e-3)
            proj_x = K[0, 0] * (pts[:, 0] / z) + K[0, 2]
            proj_y = K[1, 1] * (pts[:, 1] / z) + K[1, 2]
            proj_cx, proj_cy = float(np.mean(proj_x)), float(np.mean(proj_y))
            errs.append(float(np.hypot(proj_cx - mask_cx, proj_cy - mask_cy)))
        return float(np.mean(errs)) if errs else 0.0
