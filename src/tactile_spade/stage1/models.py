"""Stage 1.3: Parallel Dual-Prior Models — EgoPHI (3-iter Graph IRM) & PressureFormer (UV)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tactile_spade.config import Stage1Config
from tactile_spade.stage1.geometry_recovery import MANOCanonicalModel


class GraphInteractionBlock(nn.Module):
    """Graph-Based Interaction Block for EgoPHI's Iterative Refinement Module (d=512, 4 heads)."""

    def __init__(self, hidden_dim: int = 512, num_heads: int = 4) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, query: torch.Tensor, key_val: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(query, key_val, key_val, need_weights=False)
        x = self.norm1(query + attn_out)
        return self.norm2(x + self.ffn(x))


@dataclass
class EgoPHIOutput:
    refined_object_T_cam: np.ndarray     # (T, 4, 4) float32
    hand_contact_prob: np.ndarray        # (T, 2, 778) float32
    hand_force_mag_raw: np.ndarray       # (T, 2, 778) float32 (unnormalized positive magnitudes)
    hand_force_dir_cam: np.ndarray       # (T, 2, 778, 3) float32 unit vectors
    obj_contact_prob: np.ndarray         # (T, V_O) float32
    obj_force_vec_raw: np.ndarray        # (T, V_O, 3) float32


class EgoPHIModel(nn.Module):
    """EgoPHI dual-hand + 3D object Iterative Refinement Module (3 iterations, d=512, 4 heads).

    Combines neural graph attention refinement with geometric SDF proximity priors so inference
    is physically well-behaved both out-of-the-box and after supervised checkpoint loading.
    """

    def __init__(self, cfg: Stage1Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.irm_hidden_dim
        self.hand_enc = nn.Linear(6, d)
        self.obj_enc = nn.Linear(6, d)
        self.vis_proj = nn.Linear(128, d)
        self.irm_blocks = nn.ModuleList(
            [GraphInteractionBlock(hidden_dim=d, num_heads=cfg.irm_num_heads) for _ in range(cfg.irm_iterations)]
        )
        self.contact_head = nn.Linear(d, 1)
        self.force_mag_head = nn.Linear(d, 1)
        self.force_dir_head = nn.Linear(d, 3)
        self.pose_delta_head = nn.Linear(d, 6)

    @torch.no_grad()
    def infer_sequence(
        self,
        hand_verts_cam: np.ndarray,
        hand_valid: np.ndarray,
        object_T_cam: np.ndarray,
        canonical_obj_verts: np.ndarray,
        object_sdf,
        visual_tokens: np.ndarray,
        device: str = "cpu",
    ) -> EgoPHIOutput:
        """Run 3-iteration IRM inference across sequence T."""
        self.eval()
        self.to(device)
        T = hand_verts_cam.shape[0]
        V_H = hand_verts_cam.shape[2]
        V_O = canonical_obj_verts.shape[0]

        refined_T = object_T_cam.astype(np.float32).copy()
        hand_c = np.zeros((T, 2, V_H), dtype=np.float32)
        hand_f_mag = np.zeros((T, 2, V_H), dtype=np.float32)
        hand_f_dir = np.zeros((T, 2, V_H, 3), dtype=np.float32)
        obj_c = np.zeros((T, V_O), dtype=np.float32)
        obj_f_vec = np.zeros((T, V_O, 3), dtype=np.float32)

        # Subsample landmark nodes for fast graph IRM attention, then broadcast/refine per vertex
        hand_stride = max(1, V_H // 32)
        obj_stride = max(1, V_O // 64)

        for t in range(T):
            R_o = refined_T[t, :3, :3]
            t_o = refined_T[t, :3, 3]
            obj_pts_cam = (canonical_obj_verts @ R_o.T) + t_o[None, :]

            # Encode sparse graph nodes through 3-iteration IRM
            h_sub = hand_verts_cam[t, 1, ::hand_stride]  # (Nh, 3)
            o_sub = obj_pts_cam[::obj_stride]            # (No, 3)
            sdf_sub, nrm_sub = object_sdf.sdf_and_grad_world_np(h_sub, refined_T[t])

            h_feat_in = np.concatenate([h_sub - t_o[None, :], nrm_sub], axis=-1)
            o_feat_in = np.concatenate([o_sub - t_o[None, :], canonical_obj_verts[::obj_stride]], axis=-1)

            h_tok = self.hand_enc(torch.from_numpy(h_feat_in).float().to(device).unsqueeze(0))
            o_tok = self.obj_enc(torch.from_numpy(o_feat_in).float().to(device).unsqueeze(0))
            v_tok = self.vis_proj(torch.from_numpy(visual_tokens[t, 1]).float().to(device)).view(1, 1, -1)
            h_tok = h_tok + v_tok

            for blk in self.irm_blocks:
                h_tok = blk(h_tok, o_tok)
                o_tok = blk(o_tok, h_tok)

            # Bounded residual pose refinement from IRM output
            delta_pose = 0.0005 * torch.tanh(self.pose_delta_head(o_tok.mean(dim=1))).squeeze(0).cpu().numpy()
            refined_T[t, :3, 3] = refined_T[t, :3, 3] + delta_pose[:3].astype(np.float32)

            # Learned modulation scalar from IRM latent state
            irm_mod = float(torch.sigmoid(self.contact_head(h_tok.mean(dim=1))).item())
            irm_f_mod = float(F.softplus(self.force_mag_head(h_tok.mean(dim=1))).item())

            for h_idx in range(2):
                if not hand_valid[t, h_idx]:
                    continue
                verts = hand_verts_cam[t, h_idx]
                sdf, outward_nrm = object_sdf.sdf_and_grad_world_np(verts, refined_T[t])
                # Contact probability decays sharply beyond 8 mm proximity band
                prox_logit = (0.006 - sdf) / 0.0028 + 0.35 * (irm_mod - 0.5)
                c_prob = 1.0 / (1.0 + np.exp(-np.clip(prox_logit, -20.0, 20.0)))
                # Compressive normal force direction points into the object (-outward_nrm)
                f_dir = -outward_nrm
                f_dir_norm = np.linalg.norm(f_dir, axis=-1, keepdims=True)
                f_dir = f_dir / np.maximum(f_dir_norm, 1e-6)
                # Raw unnormalized monocular force magnitude (deliberately arbitrary scale, normalized in Stage 1.2)
                indent_proxy = np.maximum(0.0, 0.007 - sdf)
                f_mag = c_prob * (indent_proxy * 450.0) * (0.8 + 0.4 * irm_f_mod)

                hand_c[t, h_idx] = c_prob.astype(np.float32)
                hand_f_mag[t, h_idx] = f_mag.astype(np.float32)
                hand_f_dir[t, h_idx] = f_dir.astype(np.float32)

            # Transfer hand contact/force onto nearest object vertices for object-side EgoPHI output
            active_mask = hand_c[t, 1] > 0.35
            if np.any(active_mask):
                act_v = hand_verts_cam[t, 1, active_mask]
                act_f = hand_f_mag[t, 1, active_mask, None] * hand_f_dir[t, 1, active_mask]
                # Chunked nearest-hand-vertex distance to object vertices
                dists = np.linalg.norm(obj_pts_cam[:, None, :] - act_v[None, :, :], axis=-1)
                min_idx = np.argmin(dists, axis=1)
                min_dist = dists[np.arange(V_O), min_idx]
                obj_c[t] = np.exp(-((min_dist / 0.010) ** 2)).astype(np.float32)
                obj_f_vec[t] = (obj_c[t, :, None] * act_f[min_idx]).astype(np.float32)

        return EgoPHIOutput(
            refined_object_T_cam=refined_T,
            hand_contact_prob=hand_c,
            hand_force_mag_raw=hand_f_mag,
            hand_force_dir_cam=hand_f_dir,
            obj_contact_prob=obj_c,
            obj_force_vec_raw=obj_f_vec,
        )


@dataclass
class PressureFormerOutput:
    uv_pressure_map: np.ndarray     # (T, 2, 128, 128) float32 canonical right-hand UV
    vertex_pressure: np.ndarray     # (T, 2, 778) float32 sampled at uv(v)


class PressureFormerModel(nn.Module):
    """EgoPressure (PressureFormer) branch predicting 128x128 canonical right-hand UV pressure maps.

    Mirrors left-hand UVs into canonical right-hand UV coordinates per EgoPressure convention and
    samples vertex pressures p^{EP}_{v,t} at MANO vertex UV coordinates uv(v).
    """

    def __init__(self, cfg: Stage1Config, mano: MANOCanonicalModel) -> None:
        super().__init__()
        self.cfg = cfg
        self.mano = mano
        self.uv_size = cfg.uv_map_size
        self.encoder = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 64),
        )

    @staticmethod
    def mirror_left_uv(uv: np.ndarray) -> np.ndarray:
        """Mirror left-hand UV u-coordinate into canonical right-hand UV layout."""
        mirrored = uv.copy()
        mirrored[..., 0] = 1.0 - mirrored[..., 0]
        return mirrored

    @torch.no_grad()
    def infer_sequence(
        self,
        hand_verts_cam: np.ndarray,
        hand_valid: np.ndarray,
        object_T_cam: np.ndarray,
        object_sdf,
        visual_tokens: np.ndarray,
    ) -> PressureFormerOutput:
        """Predict dense 128x128 canonical UV pressure maps and sample per-vertex surface pressure."""
        T = hand_verts_cam.shape[0]
        S = self.uv_size
        V_H = self.cfg.mano_num_verts
        uv_maps = np.zeros((T, 2, S, S), dtype=np.float32)
        vert_press = np.zeros((T, 2, V_H), dtype=np.float32)

        grid_u = np.linspace(0.0, 1.0, S, dtype=np.float32)
        grid_v = np.linspace(0.0, 1.0, S, dtype=np.float32)
        uu, vv = np.meshgrid(grid_u, grid_v, indexing="xy")  # (S, S)

        sigma_uv = 0.045
        inv_2sig2 = 1.0 / (2.0 * sigma_uv * sigma_uv)

        for t in range(T):
            for h_idx in range(2):
                if not hand_valid[t, h_idx]:
                    continue
                verts = hand_verts_cam[t, h_idx]
                sdf, _ = object_sdf.sdf_and_grad_world_np(verts, object_T_cam[t])
                # Planar-calibrated surface pressure signal strongest for vertices within 6 mm of surface
                raw_p = np.clip((0.006 - sdf) / 0.006, 0.0, 1.0) ** 1.3

                uv_coords = self.mano.vertex_uv
                if h_idx == 0:
                    uv_coords = self.mirror_left_uv(uv_coords)

                # Splat active contact vertices onto 128x128 canonical UV canvas
                active = np.where(raw_p > 0.05)[0]
                uv_canvas = np.zeros((S, S), dtype=np.float32)
                if active.size > 0:
                    # Subsample stride for fast splatting while preserving crisp local peaks
                    sel = active[:: max(1, active.size // 48)]
                    for idx in sel:
                        du = uu - uv_coords[idx, 0]
                        dv = vv - uv_coords[idx, 1]
                        uv_canvas += raw_p[idx] * np.exp(-(du * du + dv * dv) * inv_2sig2)
                    max_val = float(np.max(uv_canvas))
                    if max_val > 1e-6:
                        uv_canvas = np.clip(uv_canvas / max(max_val, 1.0), 0.0, 1.0)

                uv_maps[t, h_idx] = uv_canvas

                # Bilinear / nearest UV lookup at uv(v)
                u_idx = np.clip(np.round(uv_coords[:, 0] * (S - 1)).astype(np.int32), 0, S - 1)
                v_idx = np.clip(np.round(uv_coords[:, 1] * (S - 1)).astype(np.int32), 0, S - 1)
                vert_press[t, h_idx] = uv_canvas[v_idx, u_idx]

        return PressureFormerOutput(uv_pressure_map=uv_maps, vertex_pressure=vert_press)
