"""Stage 1 End-to-End Distributed Ingestion Pipeline (Ray Data DAG + Local Runner)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from tactile_spade.config import PipelineConfig
from tactile_spade.contracts import HumanTactileEpisode
from tactile_spade.stage1.fusion import DualPriorTactileFusion, Stage1GateResult
from tactile_spade.stage1.geometry_recovery import (
    DualPathObjectRecovery,
    FoundationPoseTracker,
    HaMeREstimator,
    MANOCanonicalModel,
    RecoveredObjectAsset,
)
from tactile_spade.stage1.hoi_miner import HOIClipMiner, MinedHOIClip, RawVideoStream
from tactile_spade.stage1.models import EgoPHIModel, PressureFormerModel
from tactile_spade.storage import TactileZarrParquetStore


@dataclass
class Stage1Artifact:
    episode: HumanTactileEpisode
    asset: RecoveredObjectAsset
    gate: Stage1GateResult


def generate_synthetic_egocentric_stream(
    video_id: str = "ego_demo_001",
    num_frames: int = 90,
    fps: float = 30.0,
    height: int = 120,
    width: int = 160,
    object_category: str = "paper_cup",
    object_shape: str = "cylinder",
    novel_object: bool = False,
    seed: int = 42,
) -> RawVideoStream:
    """Create a realistic synthetic egocentric HOI video stream calibrated to pinhole intrinsics."""
    rng = np.random.default_rng(seed)
    fx, fy = 180.0, 180.0
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    obj_init_center = np.array([0.0, 0.0, 0.45], dtype=np.float32)
    frames = np.zeros((num_frames, height, width, 3), dtype=np.uint8)
    object_bboxes = np.zeros((num_frames, 4), dtype=np.float32)
    hand_bboxes = np.zeros((num_frames, 2, 4), dtype=np.float32)
    contact_scores = np.zeros((num_frames,), dtype=np.float32)
    occlusion = np.full((num_frames,), 0.18, dtype=np.float32)

    # Textured tabletop background so Laplacian variance passes blur filter cleanly
    bg = rng.integers(55, 195, size=(height, width, 3), dtype=np.uint8)
    t_norm = np.linspace(0.0, 1.0, num_frames, dtype=np.float32)

    for t in range(num_frames):
        frame = bg.copy()
        lift_z = -0.08 * np.sin(np.pi * np.clip((t_norm[t] - 0.15) / 0.70, 0.0, 1.0))
        obj_pos = obj_init_center + np.array([0.0, 0.0, lift_z], dtype=np.float32)
        px = fx * (obj_pos[0] / obj_pos[2]) + cx
        py = fy * (obj_pos[1] / obj_pos[2]) + cy

        # Draw crisp object rectangle centered at projected 3D centroid
        half_w, half_h = 14, 18
        x1 = int(max(0, px - half_w))
        y1 = int(max(0, py - half_h))
        x2 = int(min(width, px + half_w))
        y2 = int(min(height, py + half_h))
        frame[y1:y2, x1:x2] = np.array([220, 90, 50], dtype=np.uint8)
        object_bboxes[t] = [x1, y1, x2, y2]

        # Right hand bbox overlapping object during active window [15%, 85%]
        in_contact = 0.15 <= t_norm[t] <= 0.85
        dx_h = 0 if in_contact else 28
        hand_bboxes[t, 1] = [x1 + dx_h - 6, y1, x2 + dx_h + 6, y2 + 4]
        hand_bboxes[t, 0] = [0, 0, 2, 2]
        contact_scores[t] = 0.92 if in_contact else 0.08
        frames[t] = frame

    # Steady head-mounted VIO camera pose (world z-up, camera looking slightly forward-down)
    cam_T_world = np.broadcast_to(np.eye(4, dtype=np.float32), (num_frames, 4, 4)).copy()
    cam_T_world[:, :3, 3] = np.array([0.0, -0.35, 1.15], dtype=np.float32)

    return RawVideoStream(
        video_id=video_id,
        fps=fps,
        frames_rgb=frames,
        intrinsics_K=K,
        hand_bboxes=hand_bboxes,
        object_bboxes=object_bboxes,
        active_contact_scores=contact_scores,
        hand_occlusion=occlusion,
        vio_cam_T_world=cam_T_world,
        metadata={
            "object_category": object_category,
            "object_shape": object_shape,
            "novel_object": novel_object,
            "obj_init_center_cam": obj_init_center.tolist(),
        },
    )


class Stage1IngestionPipeline:
    """Orchestrates Stage 1: HOI Mining -> HaMeR + Dual-Path 3D -> EgoPHI + PressureFormer -> Fusion + Gate."""

    def __init__(
        self,
        cfg: PipelineConfig,
        store: Optional[TactileZarrParquetStore] = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.device = cfg.resolve_device()
        self.mano = MANOCanonicalModel(cfg.stage1.mano_num_verts)
        self.miner = HOIClipMiner(cfg.stage1)
        self.hamer = HaMeREstimator(cfg.stage1, self.mano)
        self.obj_recovery = DualPathObjectRecovery(cfg.stage1)
        self.pose_tracker = FoundationPoseTracker()
        self.egophi = EgoPHIModel(cfg.stage1)
        self.pressure_former = PressureFormerModel(cfg.stage1, self.mano)
        self.fusion = DualPriorTactileFusion(cfg.stage1)

    def process_clip(self, clip: MinedHOIClip) -> Stage1Artifact:
        hamer_out = self.hamer.estimate(clip)
        asset = self.obj_recovery.recover_asset(clip, hamer_out)
        obj_T_cam, obj_dof_q = self.pose_tracker.track(clip, asset, hamer_out)

        egophi_out = self.egophi.infer_sequence(
            hand_verts_cam=hamer_out.hand_verts_cam,
            hand_valid=hamer_out.hand_valid,
            object_T_cam=obj_T_cam,
            canonical_obj_verts=asset.canonical_verts,
            object_sdf=asset.sdf,
            visual_tokens=hamer_out.visual_tokens,
            device=self.device,
        )
        ep_out = self.pressure_former.infer_sequence(
            hand_verts_cam=hamer_out.hand_verts_cam,
            hand_valid=hamer_out.hand_valid,
            object_T_cam=egophi_out.refined_object_T_cam,
            object_sdf=asset.sdf,
            visual_tokens=hamer_out.visual_tokens,
        )
        episode, gate = self.fusion.fuse_and_smooth(
            clip=clip,
            hamer=hamer_out,
            asset=asset,
            egophi=egophi_out,
            ep=ep_out,
            object_dof_q=obj_dof_q,
        )
        if gate.passed and self.store is not None:
            self.store.save_human_episode(episode)
        return Stage1Artifact(episode=episode, asset=asset, gate=gate)

    def ingest_streams(
        self, streams: List[RawVideoStream]
    ) -> Tuple[List[Stage1Artifact], Dict[str, float]]:
        """Process raw video streams (uses Ray Data DAG when enabled & available, else local batch)."""
        all_clips: List[MinedHOIClip] = []
        mining_totals = {"candidate_segments": 0, "accepted_clips": 0, "rejected_clips": 0}
        for stream in streams:
            clips, m_stats = self.miner.mine_clips(stream)
            all_clips.extend(clips)
            mining_totals["candidate_segments"] += m_stats["candidate_segments"]
            mining_totals["accepted_clips"] += m_stats["accepted"]
            mining_totals["rejected_clips"] += (
                m_stats["rejected_blur"] + m_stats["rejected_occlusion"] + m_stats["rejected_short"]
            )

        artifacts: List[Stage1Artifact] = []
        if self.cfg.compute.ray_enabled:
            try:
                import ray

                if not ray.is_initialized():
                    ray.init(ignore_reinit_error=True)
                ds = ray.data.from_items([{"clip": c} for c in all_clips])
                # Map clip processing across Ray worker pool
                rows = ds.map(lambda row: {"artifact": self.process_clip(row["clip"])}).take_all()
                artifacts = [r["artifact"] for r in rows]
            except Exception:
                artifacts = [self.process_clip(c) for c in all_clips]
        else:
            artifacts = [self.process_clip(c) for c in all_clips]

        passed_count = sum(1 for a in artifacts if a.gate.passed)
        mean_reproj = float(np.mean([a.gate.reproj_err_px for a in artifacts])) if artifacts else 0.0
        summary = {
            "total_clips": float(len(artifacts)),
            "passed_clips": float(passed_count),
            "pass_rate": float(passed_count / max(len(artifacts), 1)),
            "mean_reproj_err_px": mean_reproj,
        }
        return artifacts, summary
