"""Immutable chunked Zarr v3 array store + Apache Parquet episode manifest index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

from tactile_spade.contracts import (
    CosmosVisuoTactileClip,
    HumanTactileEpisode,
    VerifiedRobotEpisode,
)


class TactileZarrParquetStore:
    """Stores Stage 1, Stage 2, and Stage 3 episodes in chunked Zarr v3 arrays with Parquet manifests."""

    def __init__(self, root_dir: str | Path, chunk_t: int = 64) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_t = chunk_t
        self.human_dir = self.root_dir / "human_episodes"
        self.robot_dir = self.root_dir / "robot_episodes"
        self.cosmos_dir = self.root_dir / "cosmos_clips"
        self.human_dir.mkdir(parents=True, exist_ok=True)
        self.robot_dir.mkdir(parents=True, exist_ok=True)
        self.cosmos_dir.mkdir(parents=True, exist_ok=True)
        self.human_manifest_path = self.root_dir / "human_manifest.parquet"
        self.robot_manifest_path = self.root_dir / "robot_manifest.parquet"
        self.cosmos_manifest_path = self.root_dir / "cosmos_manifest.parquet"

    def _chunks_for(self, arr: np.ndarray) -> Tuple[int, ...]:
        if arr.ndim == 0:
            return ()
        return (min(self.chunk_t, max(1, arr.shape[0])),) + arr.shape[1:]

    def _write_array(self, group: zarr.Group, name: str, arr: np.ndarray) -> None:
        chunks = self._chunks_for(arr)
        group.create_array(name=name, data=arr, chunks=chunks, overwrite=True)

    def _append_manifest(self, manifest_path: Path, row: Dict[str, Any], key_col: str) -> None:
        rows: List[Dict[str, Any]] = []
        if manifest_path.exists():
            table = pq.read_table(manifest_path)
            rows = [r for r in table.to_pylist() if r.get(key_col) != row[key_col]]
        rows.append(row)
        new_table = pa.Table.from_pylist(rows)
        pq.write_table(new_table, manifest_path)

    # ------------------------------------------------------------------
    # Stage 1: HumanTactileEpisode
    # ------------------------------------------------------------------

    def save_human_episode(self, ep: HumanTactileEpisode) -> Path:
        ep.validate()
        ep_path = self.human_dir / f"{ep.episode_id}.zarr"
        grp = zarr.open_group(str(ep_path), mode="w")
        grp.attrs["episode_id"] = ep.episode_id
        grp.attrs["fps"] = float(ep.fps)
        grp.attrs["T"] = int(ep.T)
        grp.attrs["object_asset_uri"] = ep.object_asset_uri
        grp.attrs["object_is_articulated"] = bool(ep.object_is_articulated)
        grp.attrs["has_object_dof_q"] = ep.object_dof_q is not None
        grp.attrs["reproj_err_px"] = float(ep.reproj_err_px)
        grp.attrs["interpenetration_cm3"] = float(ep.interpenetration_cm3)
        grp.attrs["temporal_jitter_m"] = float(ep.temporal_jitter_m)

        arrays = {
            "intrinsics_K": ep.intrinsics_K.astype(np.float32),
            "cam_T_world": ep.cam_T_world.astype(np.float32),
            "hand_valid": ep.hand_valid.astype(np.bool_),
            "mano_pose": ep.mano_pose.astype(np.float32),
            "mano_betas": ep.mano_betas.astype(np.float32),
            "mano_trans": ep.mano_trans.astype(np.float32),
            "hand_verts_cam": ep.hand_verts_cam.astype(np.float32),
            "object_T_cam": ep.object_T_cam.astype(np.float32),
            "object_verts_cam": ep.object_verts_cam.astype(np.float32),
            "uv_pressure_map": ep.uv_pressure_map.astype(np.float32),
            "hand_contact_prob": ep.hand_contact_prob.astype(np.float32),
            "hand_force_dir_cam": ep.hand_force_dir_cam.astype(np.float32),
            "hand_force_mag_rel": ep.hand_force_mag_rel.astype(np.float32),
            "obj_contact_prob": ep.obj_contact_prob.astype(np.float32),
            "obj_force_vec_rel": ep.obj_force_vec_rel.astype(np.float32),
            "fusion_confidence": ep.fusion_confidence.astype(np.float32),
        }
        if ep.object_dof_q is not None:
            arrays["object_dof_q"] = ep.object_dof_q.astype(np.float32)
        for name, arr in arrays.items():
            self._write_array(grp, name, arr)

        self._append_manifest(
            self.human_manifest_path,
            {
                "episode_id": ep.episode_id,
                "zarr_path": str(ep_path),
                "fps": float(ep.fps),
                "T": int(ep.T),
                "object_asset_uri": ep.object_asset_uri,
                "object_is_articulated": bool(ep.object_is_articulated),
                "mean_fusion_conf": float(np.mean(ep.fusion_confidence)),
                "reproj_err_px": float(ep.reproj_err_px),
                "interpenetration_cm3": float(ep.interpenetration_cm3),
                "temporal_jitter_m": float(ep.temporal_jitter_m),
            },
            key_col="episode_id",
        )
        return ep_path

    def load_human_episode(self, episode_id: str) -> HumanTactileEpisode:
        ep_path = self.human_dir / f"{episode_id}.zarr"
        grp = zarr.open_group(str(ep_path), mode="r")
        has_dof = bool(grp.attrs.get("has_object_dof_q", False))
        ep = HumanTactileEpisode(
            episode_id=str(grp.attrs["episode_id"]),
            fps=float(grp.attrs["fps"]),
            T=int(grp.attrs["T"]),
            intrinsics_K=np.asarray(grp["intrinsics_K"]),
            cam_T_world=np.asarray(grp["cam_T_world"]),
            hand_valid=np.asarray(grp["hand_valid"]),
            mano_pose=np.asarray(grp["mano_pose"]),
            mano_betas=np.asarray(grp["mano_betas"]),
            mano_trans=np.asarray(grp["mano_trans"]),
            hand_verts_cam=np.asarray(grp["hand_verts_cam"]),
            object_asset_uri=str(grp.attrs["object_asset_uri"]),
            object_is_articulated=bool(grp.attrs["object_is_articulated"]),
            object_dof_q=np.asarray(grp["object_dof_q"]) if has_dof else None,
            object_T_cam=np.asarray(grp["object_T_cam"]),
            object_verts_cam=np.asarray(grp["object_verts_cam"]),
            uv_pressure_map=np.asarray(grp["uv_pressure_map"]),
            hand_contact_prob=np.asarray(grp["hand_contact_prob"]),
            hand_force_dir_cam=np.asarray(grp["hand_force_dir_cam"]),
            hand_force_mag_rel=np.asarray(grp["hand_force_mag_rel"]),
            obj_contact_prob=np.asarray(grp["obj_contact_prob"]),
            obj_force_vec_rel=np.asarray(grp["obj_force_vec_rel"]),
            fusion_confidence=np.asarray(grp["fusion_confidence"]),
            reproj_err_px=float(grp.attrs.get("reproj_err_px", 0.0)),
            interpenetration_cm3=float(grp.attrs.get("interpenetration_cm3", 0.0)),
            temporal_jitter_m=float(grp.attrs.get("temporal_jitter_m", 0.0)),
        )
        ep.validate()
        return ep

    # ------------------------------------------------------------------
    # Stage 2: VerifiedRobotEpisode
    # ------------------------------------------------------------------

    def save_robot_episode(self, ep: VerifiedRobotEpisode) -> Path:
        ep.validate()
        ep_path = self.robot_dir / f"{ep.episode_id}.zarr"
        grp = zarr.open_group(str(ep_path), mode="w")
        grp.attrs["episode_id"] = ep.episode_id
        grp.attrs["source_human_id"] = ep.source_human_id
        grp.attrs["urdf_hash"] = ep.urdf_hash
        grp.attrs["joint_names"] = list(ep.joint_names)
        grp.attrs["sim_dt"] = float(ep.sim_dt)
        grp.attrs["T"] = int(ep.T)
        grp.attrs["has_object_dof_q"] = ep.object_dof_q is not None
        grp.attrs["verified_physics_json"] = json.dumps(ep.verified_physics)
        grp.attrs["replay_pos_err_m"] = float(ep.replay_pos_err_m)
        grp.attrs["replay_rot_err_rad"] = float(ep.replay_rot_err_rad)
        grp.attrs["tactile_taxonomy_tags"] = list(ep.tactile_taxonomy_tags)

        arrays = {
            "wrist_T_world": ep.wrist_T_world.astype(np.float32),
            "q": ep.q.astype(np.float32),
            "qd": ep.qd.astype(np.float32),
            "tau": ep.tau.astype(np.float32),
            "taxel_pressure_pa": ep.taxel_pressure_pa.astype(np.float32),
            "canonical_pressure_img": ep.canonical_pressure_img.astype(np.float32),
            "contact_points_world": ep.contact_points_world.astype(np.float32),
            "contact_normals_world": ep.contact_normals_world.astype(np.float32),
            "contact_forces_world": ep.contact_forces_world.astype(np.float32),
            "contact_link_ids": ep.contact_link_ids.astype(np.int16),
            "object_net_wrench_world": ep.object_net_wrench_world.astype(np.float32),
            "object_T_world": ep.object_T_world.astype(np.float32),
        }
        if ep.object_dof_q is not None:
            arrays["object_dof_q"] = ep.object_dof_q.astype(np.float32)
        for name, arr in arrays.items():
            self._write_array(grp, name, arr)

        peak_pa = float(np.max(ep.taxel_pressure_pa))
        self._append_manifest(
            self.robot_manifest_path,
            {
                "episode_id": ep.episode_id,
                "source_human_id": ep.source_human_id,
                "urdf_hash": ep.urdf_hash,
                "zarr_path": str(ep_path),
                "T": int(ep.T),
                "sim_dt": float(ep.sim_dt),
                "peak_pressure_kpa": peak_pa / 1000.0,
                "replay_pos_err_m": float(ep.replay_pos_err_m),
                "replay_rot_err_rad": float(ep.replay_rot_err_rad),
                "mass_kg": float(ep.verified_physics.get("mass", 0.0)),
                "mu_static": float(ep.verified_physics.get("mu_static", 0.0)),
                "tags_csv": ",".join(ep.tactile_taxonomy_tags),
            },
            key_col="episode_id",
        )
        return ep_path

    def load_robot_episode(self, episode_id: str) -> VerifiedRobotEpisode:
        ep_path = self.robot_dir / f"{episode_id}.zarr"
        grp = zarr.open_group(str(ep_path), mode="r")
        has_dof = bool(grp.attrs.get("has_object_dof_q", False))
        ep = VerifiedRobotEpisode(
            episode_id=str(grp.attrs["episode_id"]),
            source_human_id=str(grp.attrs["source_human_id"]),
            urdf_hash=str(grp.attrs["urdf_hash"]),
            joint_names=list(grp.attrs["joint_names"]),
            sim_dt=float(grp.attrs["sim_dt"]),
            T=int(grp.attrs["T"]),
            wrist_T_world=np.asarray(grp["wrist_T_world"]),
            q=np.asarray(grp["q"]),
            qd=np.asarray(grp["qd"]),
            tau=np.asarray(grp["tau"]),
            taxel_pressure_pa=np.asarray(grp["taxel_pressure_pa"]),
            canonical_pressure_img=np.asarray(grp["canonical_pressure_img"]),
            contact_points_world=np.asarray(grp["contact_points_world"]),
            contact_normals_world=np.asarray(grp["contact_normals_world"]),
            contact_forces_world=np.asarray(grp["contact_forces_world"]),
            contact_link_ids=np.asarray(grp["contact_link_ids"]),
            object_net_wrench_world=np.asarray(grp["object_net_wrench_world"]),
            object_T_world=np.asarray(grp["object_T_world"]),
            object_dof_q=np.asarray(grp["object_dof_q"]) if has_dof else None,
            verified_physics=json.loads(str(grp.attrs["verified_physics_json"])),
            replay_pos_err_m=float(grp.attrs["replay_pos_err_m"]),
            replay_rot_err_rad=float(grp.attrs["replay_rot_err_rad"]),
            tactile_taxonomy_tags=list(grp.attrs["tactile_taxonomy_tags"]),
        )
        ep.validate()
        return ep

    # ------------------------------------------------------------------
    # Stage 3: CosmosVisuoTactileClip
    # ------------------------------------------------------------------

    def save_cosmos_clip(self, clip: CosmosVisuoTactileClip) -> Path:
        clip_path = self.cosmos_dir / f"{clip.clip_id}.zarr"
        grp = zarr.open_group(str(clip_path), mode="w")
        grp.attrs["clip_id"] = clip.clip_id
        grp.attrs["source_robot_episode_id"] = clip.source_robot_episode_id
        grp.attrs["fps"] = float(clip.fps)
        grp.attrs["T"] = int(clip.T)
        grp.attrs["prompt"] = clip.prompt
        grp.attrs["negative_prompt"] = clip.negative_prompt
        grp.attrs["controlnet_spec_json"] = json.dumps(clip.controlnet_spec)
        grp.attrs["mask_iou_score"] = float(clip.mask_iou_score)
        grp.attrs["cosmos_reason_score"] = float(clip.cosmos_reason_score)
        grp.attrs["passed_audit"] = bool(clip.passed_audit)
        grp.attrs["domain_tags"] = list(clip.domain_tags)

        for name, arr in [
            ("photoreal_rgb", clip.photoreal_rgb.astype(np.uint8)),
            ("sim_depth", clip.sim_depth.astype(np.float32)),
            ("sim_seg", clip.sim_seg.astype(np.uint8)),
            ("sim_edge", clip.sim_edge.astype(np.uint8)),
        ]:
            self._write_array(grp, name, arr)

        self._append_manifest(
            self.cosmos_manifest_path,
            {
                "clip_id": clip.clip_id,
                "source_robot_episode_id": clip.source_robot_episode_id,
                "zarr_path": str(clip_path),
                "T": int(clip.T),
                "mask_iou_score": float(clip.mask_iou_score),
                "cosmos_reason_score": float(clip.cosmos_reason_score),
                "passed_audit": bool(clip.passed_audit),
                "domain_tags_csv": ",".join(clip.domain_tags),
            },
            key_col="clip_id",
        )
        return clip_path

    def list_manifest(self, kind: str = "robot") -> List[Dict[str, Any]]:
        path_map = {
            "human": self.human_manifest_path,
            "robot": self.robot_manifest_path,
            "cosmos": self.cosmos_manifest_path,
        }
        p = path_map[kind]
        if not p.exists():
            return []
        return pq.read_table(p).to_pylist()
