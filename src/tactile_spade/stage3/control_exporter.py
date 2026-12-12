"""Stage 3.2: Multi-Channel Egocentric Control Exporter & Cosmos-Transfer 2.5 JSON Spec Builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple
import numpy as np
from scipy.ndimage import sobel

from tactile_spade.config import Stage3Config
from tactile_spade.contracts import VerifiedRobotEpisode
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel


@dataclass
class MultiChannelControlStream:
    """Synchronized simulator control streams for geometry-locked Cosmos-Transfer 2.5."""

    episode_id: str
    fps: float
    rgb_sim: np.ndarray      # (T, H, W, 3) uint8
    depth: np.ndarray        # (T, H, W) float32 in [0, 1]
    seg: np.ndarray          # (T, H, W) uint8 (0=bg, 1=object, 2=robot_links, 3=fingertips)
    edge: np.ndarray         # (T, H, W) uint8 Canny/Sobel boundary map


class MultiChannelControlExporter:
    """Renders geometry-locked egocentric rgb_sim, depth, seg, and edge streams + Cosmos JSON specs."""

    def __init__(self, cfg: Stage3Config, robot: RobotHandURDFModel) -> None:
        self.cfg = cfg
        self.robot = robot
        self.tip_link_ids = set(robot.fingertip_link_ids)

    def render_control_streams(
        self,
        ep: VerifiedRobotEpisode,
        height: int | None = None,
        width: int | None = None,
        max_frames: int | None = None,
    ) -> MultiChannelControlStream:
        H = height or min(self.cfg.render_height, 120)
        W = width or min(self.cfg.render_width, 160)
        T = ep.T if max_frames is None else min(ep.T, max_frames)

        rgb = np.zeros((T, H, W, 3), dtype=np.uint8)
        depth = np.ones((T, H, W), dtype=np.float32)
        seg = np.zeros((T, H, W), dtype=np.uint8)
        edge = np.zeros((T, H, W), dtype=np.uint8)

        # Synthetic egocentric pinhole camera positioned above/behind wrist looking toward object
        fx = W * 1.15
        fy = H * 1.15
        cx, cy = W * 0.5, H * 0.5
        yy, xx = np.mgrid[0:H, 0:W]

        for t in range(T):
            obj_c = ep.object_T_world[t, :3, 3]
            cam_pos = obj_c + np.array([0.0, -0.32, 0.24], dtype=np.float32)
            # Build look-at rotation matrix
            fwd = obj_c - cam_pos
            fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            right = right / max(float(np.linalg.norm(right)), 1e-6)
            down = np.cross(fwd, right)
            R_cw = np.stack([right, down, fwd], axis=0)  # world -> cam

            frame_rgb = np.full((H, W, 3), 42, dtype=np.uint8)
            frame_z = np.full((H, W), 1.5, dtype=np.float32)
            frame_seg = np.zeros((H, W), dtype=np.uint8)

            def _splat_sphere(pt_w: np.ndarray, rad_m: float, color: Tuple[int, int, int], seg_id: int) -> None:
                p_c = R_cw @ (pt_w - cam_pos)
                if p_c[2] <= 0.05:
                    return
                u = fx * (p_c[0] / p_c[2]) + cx
                v = fy * (p_c[1] / p_c[2]) + cy
                r_px = max(2.0, fx * (rad_m / p_c[2]))
                dist2 = (xx - u) ** 2 + (yy - v) ** 2
                mask = (dist2 <= r_px * r_px) & (p_c[2] < frame_z)
                frame_z[mask] = float(p_c[2])
                frame_seg[mask] = seg_id
                # Simple Lambertian sphere shading
                shade = np.clip(1.0 - 0.35 * np.sqrt(np.maximum(dist2[mask], 0.0)) / r_px, 0.45, 1.0)
                for ch in range(3):
                    frame_rgb[mask, ch] = np.clip(color[ch] * shade, 0, 255).astype(np.uint8)

            # 1. Draw target object (seg_id = 1)
            _splat_sphere(obj_c, rad_m=0.042, color=(190, 130, 85), seg_id=1)

            # 2. Draw robot links (seg_id = 2) and fingertips (seg_id = 3)
            link_T, _, _ = self.robot.forward_kinematics_np(ep.q[t])
            for lid, lname in enumerate(self.robot.link_names):
                if lname in ("world", "wrist_tx_link", "wrist_ty_link", "wrist_tz_link", "wrist_rx_link", "wrist_ry_link"):
                    continue
                pt_w = link_T[lid, :3, 3].astype(np.float32)
                if lid in self.tip_link_ids:
                    _splat_sphere(pt_w, rad_m=0.014, color=(35, 35, 40), seg_id=3)
                elif lname == "palm_link":
                    _splat_sphere(pt_w, rad_m=0.032, color=(140, 145, 155), seg_id=2)
                else:
                    _splat_sphere(pt_w, rad_m=0.012, color=(155, 160, 168), seg_id=2)

            # Normalize depth to [0, 1]
            z_norm = np.clip((frame_z - 0.10) / 1.20, 0.0, 1.0)

            # Edge map from depth + segmentation boundaries
            gx_s = sobel(frame_seg.astype(np.float32), axis=1)
            gy_s = sobel(frame_seg.astype(np.float32), axis=0)
            gx_z = sobel(z_norm, axis=1) * 12.0
            gy_z = sobel(z_norm, axis=0) * 12.0
            mag = np.hypot(gx_s, gy_s) + np.hypot(gx_z, gy_z)
            edge_u8 = np.clip(mag * 85.0, 0, 255).astype(np.uint8)

            rgb[t] = frame_rgb
            depth[t] = z_norm
            seg[t] = frame_seg
            edge[t] = edge_u8

        return MultiChannelControlStream(
            episode_id=ep.episode_id,
            fps=float(self.cfg.render_fps),
            rgb_sim=rgb,
            depth=depth,
            seg=seg,
            edge=edge,
        )

    def build_controlnet_spec(
        self,
        episode_id: str,
        prompt: str,
        uri_prefix: str = "s3://tactile-spade/controls",
        negative_prompt: str = "floating fingers, fused digits, interpenetrating mesh, cartoon, low contrast",
    ) -> Dict[str, Any]:
        """Emit exact Section 5.2 Cosmos-Transfer 2.5 JSON controlnet_specs payload."""
        w = self.cfg.control_weights
        return {
            "model": self.cfg.cosmos_transfer_model,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "video_config": {
                "fps": int(self.cfg.render_fps),
                "resolution": f"{self.cfg.render_height}p",
                "autoregressive_sliding_window": True,
            },
            "controlnet_specs": {
                "depth": {
                    "video_path": f"{uri_prefix}/{episode_id}/depth.mp4",
                    "control_weight": float(w.get("depth", 0.85)),
                },
                "segmentation": {
                    "video_path": f"{uri_prefix}/{episode_id}/seg.mp4",
                    "control_weight": float(w.get("segmentation", 0.90)),
                },
                "edge": {
                    "video_path": f"{uri_prefix}/{episode_id}/edge.mp4",
                    "control_weight": float(w.get("edge", 0.70)),
                },
                "vis_blur": {
                    "video_path": f"{uri_prefix}/{episode_id}/rgb.mp4",
                    "control_weight": float(w.get("vis_blur", 0.25)),
                },
            },
        }
