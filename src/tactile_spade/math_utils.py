"""Core mathematical primitives: SE(3) Lie algebra, SDFs, curvature, Sinkhorn W2, Chamfer Distance."""

from __future__ import annotations

from typing import Tuple
import numpy as np
from scipy.signal import savgol_filter
import torch


# ---------------------------------------------------------------------------
# SO(3) / SE(3) Lie Algebra Utilities
# ---------------------------------------------------------------------------

def skew(w: np.ndarray) -> np.ndarray:
    """Convert 3-vector to 3x3 skew-symmetric matrix."""
    return np.array(
        [
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ],
        dtype=np.float64,
    )


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Rodrigues exponential map so(3) -> SO(3)."""
    if not np.all(np.isfinite(omega)):
        return np.eye(3, dtype=np.float64)
    theta = float(np.linalg.norm(omega))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + skew(omega)
    k = omega / theta
    K = skew(k)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) axis-angle vector."""
    cos_theta = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    if np.pi - theta < 1e-5:
        # Handle near-pi rotations robustly
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        axis = np.sqrt(diag)
        if R[2, 1] - R[1, 2] < 0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0:
            axis[2] = -axis[2]
        n = np.linalg.norm(axis)
        axis = axis / max(n, 1e-8)
        return theta * axis
    w = (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64
    )
    return w


def se3_inverse(T: np.ndarray) -> np.ndarray:
    """Invert (4, 4) or (..., 4, 4) rigid transform."""
    R = T[..., :3, :3]
    t = T[..., :3, 3:4]
    R_T = np.swapaxes(R, -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3] = R_T
    out[..., :3, 3:4] = -R_T @ t
    out[..., 3, 3] = 1.0
    return out


def rotation_error_rad(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic rotation error in radians between two 3x3 rotation matrices."""
    R_diff = R_a.T @ R_b
    cos_val = np.clip((np.trace(R_diff) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.arccos(cos_val))


def smooth_se3_trajectory(
    poses: np.ndarray,
    window_length: int = 7,
    polyorder: int = 2,
) -> np.ndarray:
    """Smooth a (T, 4, 4) SE(3) trajectory via Lie-algebra tangent-space Savitzky-Golay spline."""
    T = poses.shape[0]
    if T < 3:
        return poses.astype(np.float32, copy=True)

    win = min(window_length, T if T % 2 == 1 else T - 1)
    win = max(win, 3)
    poly = min(polyorder, win - 1)

    trans = poses[:, :3, 3].astype(np.float64)
    trans_smooth = savgol_filter(trans, window_length=win, polyorder=poly, axis=0)

    # Unwrap rotations relative to midpoint reference frame in tangent space
    R_ref = poses[T // 2, :3, :3].astype(np.float64)
    xi = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        xi[t] = so3_log(R_ref.T @ poses[t, :3, :3].astype(np.float64))
    xi_smooth = savgol_filter(xi, window_length=win, polyorder=poly, axis=0)

    out = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()
    for t in range(T):
        out[t, :3, :3] = (R_ref @ so3_exp(xi_smooth[t])).astype(np.float32)
        out[t, :3, 3] = trans_smooth[t].astype(np.float32)
    return out


def smooth_array_savgol(arr: np.ndarray, window_length: int = 7, polyorder: int = 2, axis: int = 0) -> np.ndarray:
    """Apply Savitzky-Golay filter safely even on short sequences."""
    T = arr.shape[axis]
    if T < 3:
        return arr.copy()
    win = min(window_length, T if T % 2 == 1 else T - 1)
    win = max(win, 3)
    poly = min(polyorder, win - 1)
    return savgol_filter(arr.astype(np.float64), window_length=win, polyorder=poly, axis=axis).astype(arr.dtype)


# ---------------------------------------------------------------------------
# Differentiable & Analytical Object SDF Primitives (CPU/GPU)
# ---------------------------------------------------------------------------

class AnalyticObjectSDF:
    """Analytical & mesh-backed Signed Distance Field for fast GPU/CPU tactile queries.

    Supports sphere, cylinder, box, thin_cup (hollow cylinder), and point-cloud proxy SDFs.
    Convention: SDF < 0 inside object, SDF > 0 outside object, gradient points outward.
    """

    def __init__(
        self,
        shape: str = "cylinder",
        extents: Tuple[float, float, float] = (0.032, 0.032, 0.10),
    ) -> None:
        self.shape = shape
        self.extents = np.asarray(extents, dtype=np.float32)

    def sdf_and_grad_local_np(self, pts_local: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate SDF and outward unit normal in object local frame. pts_local: (..., 3)."""
        pts = np.asarray(pts_local, dtype=np.float64)
        orig_shape = pts.shape[:-1]
        p = pts.reshape(-1, 3)
        eps = 1e-8

        if self.shape == "sphere":
            r = float(self.extents[0])
            norm = np.linalg.norm(p, axis=-1)
            sdf = norm - r
            grad = p / np.maximum(norm[:, None], eps)
            grad[norm < eps] = np.array([0.0, 0.0, 1.0])
        elif self.shape in ("cylinder", "thin_cup"):
            r = float(self.extents[0])
            half_h = float(self.extents[2]) * 0.5
            radial = np.linalg.norm(p[:, :2], axis=-1)
            d_rad = radial - r
            d_z = np.abs(p[:, 2]) - half_h
            outside = np.sqrt(np.maximum(d_rad, 0.0) ** 2 + np.maximum(d_z, 0.0) ** 2)
            inside = np.minimum(np.maximum(d_rad, d_z), 0.0)
            sdf = outside + inside

            grad = np.zeros_like(p)
            rad_dir = p[:, :2] / np.maximum(radial[:, None], eps)
            z_dir = np.where(p[:, 2] >= 0.0, 1.0, -1.0)
            # Dominant axis for interior, combined for exterior
            ext_mask = (d_rad > 0.0) | (d_z > 0.0)
            if np.any(ext_mask):
                gx = np.maximum(d_rad[ext_mask], 0.0)[:, None] * rad_dir[ext_mask]
                gz = np.maximum(d_z[ext_mask], 0.0) * z_dir[ext_mask]
                g = np.concatenate([gx, gz[:, None]], axis=-1)
                gn = np.linalg.norm(g, axis=-1, keepdims=True)
                grad[ext_mask] = g / np.maximum(gn, eps)
            int_mask = ~ext_mask
            if np.any(int_mask):
                rad_dom = d_rad[int_mask] >= d_z[int_mask]
                g_int = np.zeros((int(np.sum(int_mask)), 3), dtype=np.float64)
                g_int[rad_dom, :2] = rad_dir[int_mask][rad_dom]
                g_int[~rad_dom, 2] = z_dir[int_mask][~rad_dom]
                grad[int_mask] = g_int
        else:
            # Axis-aligned box with half-extents = extents / 2
            b = self.extents.astype(np.float64) * 0.5
            q = np.abs(p) - b[None, :]
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
            inside = np.minimum(np.max(q, axis=-1), 0.0)
            sdf = outside + inside
            sign_p = np.where(p >= 0.0, 1.0, -1.0)
            grad = np.zeros_like(p)
            ext_mask = np.any(q > 0.0, axis=-1)
            if np.any(ext_mask):
                g = np.maximum(q[ext_mask], 0.0) * sign_p[ext_mask]
                grad[ext_mask] = g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), eps)
            int_mask = ~ext_mask
            if np.any(int_mask):
                idx = np.argmax(q[int_mask], axis=-1)
                g_int = np.zeros((int(np.sum(int_mask)), 3), dtype=np.float64)
                g_int[np.arange(len(idx)), idx] = sign_p[int_mask][np.arange(len(idx)), idx]
                grad[int_mask] = g_int

        return sdf.reshape(orig_shape).astype(np.float32), grad.reshape(*orig_shape, 3).astype(np.float32)

    def sdf_and_grad_world_np(
        self, pts_world: np.ndarray, object_T_world: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate SDF and outward unit normal in world frame given object_T_world (4, 4)."""
        R = object_T_world[:3, :3].astype(np.float64)
        t = object_T_world[:3, 3].astype(np.float64)
        pts_local = (pts_world.astype(np.float64) - t) @ R
        sdf, grad_local = self.sdf_and_grad_local_np(pts_local)
        grad_world = (grad_local.astype(np.float64) @ R.T).astype(np.float32)
        return sdf, grad_world

    def sdf_and_grad_world_torch(
        self,
        pts_world: torch.Tensor,
        obj_pos: torch.Tensor,
        obj_rot: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorized GPU SDF evaluation.
        pts_world: (B, N, 3)
        obj_pos: (B, 3)
        obj_rot: (B, 3, 3)
        Returns: sdf (B, N), grad_world (B, N, 3)
        """
        device = pts_world.device
        dtype = pts_world.dtype
        eps = 1e-7
        p = torch.bmm(pts_world - obj_pos.unsqueeze(1), obj_rot)  # world -> local

        if self.shape == "sphere":
            r = float(self.extents[0])
            norm = torch.linalg.norm(p, dim=-1)
            sdf = norm - r
            grad_local = p / torch.clamp(norm.unsqueeze(-1), min=eps)
        elif self.shape in ("cylinder", "thin_cup"):
            r = float(self.extents[0])
            half_h = float(self.extents[2]) * 0.5
            radial = torch.linalg.norm(p[..., :2], dim=-1)
            d_rad = radial - r
            d_z = torch.abs(p[..., 2]) - half_h
            outside = torch.sqrt(torch.clamp(d_rad, min=0.0) ** 2 + torch.clamp(d_z, min=0.0) ** 2)
            inside = torch.clamp(torch.maximum(d_rad, d_z), max=0.0)
            sdf = outside + inside

            rad_dir = p[..., :2] / torch.clamp(radial.unsqueeze(-1), min=eps)
            z_dir = torch.where(p[..., 2] >= 0.0, 1.0, -1.0)
            ext_mask = (d_rad > 0.0) | (d_z > 0.0)

            gx = torch.clamp(d_rad, min=0.0).unsqueeze(-1) * rad_dir
            gz = (torch.clamp(d_z, min=0.0) * z_dir).unsqueeze(-1)
            g_ext = torch.cat([gx, gz], dim=-1)
            g_ext = g_ext / torch.clamp(torch.linalg.norm(g_ext, dim=-1, keepdim=True), min=eps)

            rad_dom = (d_rad >= d_z).unsqueeze(-1)
            g_int_rad = torch.cat([rad_dir, torch.zeros_like(z_dir).unsqueeze(-1)], dim=-1)
            g_int_z = torch.cat([torch.zeros_like(rad_dir), z_dir.unsqueeze(-1)], dim=-1)
            g_int = torch.where(rad_dom, g_int_rad, g_int_z)
            grad_local = torch.where(ext_mask.unsqueeze(-1), g_ext, g_int)
        else:
            b = torch.tensor(self.extents * 0.5, device=device, dtype=dtype).view(1, 1, 3)
            q = torch.abs(p) - b
            outside = torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1)
            inside = torch.clamp(torch.max(q, dim=-1).values, max=0.0)
            sdf = outside + inside
            sign_p = torch.where(p >= 0.0, 1.0, -1.0)
            ext_mask = (q > 0.0).any(dim=-1)
            g_ext = torch.clamp(q, min=0.0) * sign_p
            g_ext = g_ext / torch.clamp(torch.linalg.norm(g_ext, dim=-1, keepdim=True), min=eps)
            idx = torch.argmax(q, dim=-1)
            one_hot = torch.nn.functional.one_hot(idx, num_classes=3).to(dtype)
            g_int = one_hot * sign_p
            grad_local = torch.where(ext_mask.unsqueeze(-1), g_ext, g_int)

        grad_world = torch.bmm(grad_local, obj_rot.transpose(-1, -2))
        return sdf, grad_world


# ---------------------------------------------------------------------------
# Local Curvature, Sinkhorn Wasserstein-2, and Chamfer Distance
# ---------------------------------------------------------------------------

def estimate_local_mean_curvature(
    query_points: np.ndarray,
    surface_points: np.ndarray,
    radius: float = 0.015,
) -> np.ndarray:
    """Estimate local mean curvature kappa(x_v) via PCA surface variation within radius r."""
    # query_points: (M, 3), surface_points: (V_O, 3)
    if query_points.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)
    diff = query_points[:, None, :] - surface_points[None, :, :]  # (M, V_O, 3)
    dists_sq = np.sum(diff * diff, axis=-1)
    r_sq = radius * radius
    kappas = np.zeros((query_points.shape[0],), dtype=np.float32)
    for i in range(query_points.shape[0]):
        idx = np.where(dists_sq[i] <= r_sq)[0]
        if idx.size < 4:
            # Fallback to 8 nearest neighbors
            idx = np.argpartition(dists_sq[i], min(8, surface_points.shape[0] - 1))[:8]
        patch = surface_points[idx]
        centered = patch - patch.mean(axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(len(idx) - 1, 1)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.maximum(eigvals, 0.0)
        # Surface variation lambda_0 / (lambda_0 + lambda_1 + lambda_2) scaled by 1/r -> curvature (1/m)
        denom = float(np.sum(eigvals)) + 1e-10
        surf_var = float(eigvals[0]) / denom
        kappas[i] = np.float32((3.0 * surf_var) / max(radius, 1e-4))
    return kappas


def sinkhorn_wasserstein2(
    p: np.ndarray,
    q: np.ndarray,
    cost_matrix: np.ndarray,
    reg: float = 0.05,
    num_iters: int = 30,
) -> Tuple[float, np.ndarray]:
    """Compute entropic regularized Sinkhorn / Wasserstein-2 squared distance & transport plan.

    p: (N,) non-negative histogram (will be normalized)
    q: (M,) non-negative histogram (will be normalized)
    cost_matrix: (N, M) squared ground metric ||x_i - y_j||^2
    Returns: (w2_sq, transport_plan)
    """
    p_sum = float(np.sum(p))
    q_sum = float(np.sum(q))
    if p_sum <= 1e-12 or q_sum <= 1e-12:
        return 0.0, np.zeros((len(p), len(q)), dtype=np.float64)

    a = np.maximum(p.astype(np.float64), 0.0) / p_sum
    b = np.maximum(q.astype(np.float64), 0.0) / q_sum
    C = cost_matrix.astype(np.float64)
    c_scale = max(float(np.max(C)), 1e-8)
    C_norm = C / c_scale

    K = np.exp(-C_norm / max(reg, 1e-4))
    K = np.maximum(K, 1e-300)
    u = np.ones_like(a)
    v = np.ones_like(b)
    for _ in range(num_iters):
        u = a / np.maximum(K @ v, 1e-300)
        v = b / np.maximum(K.T @ u, 1e-300)

    plan = (u[:, None] * K) * v[None, :]
    w2_sq = float(np.sum(plan * C))
    return w2_sq, plan


def sinkhorn_divergence_w2(
    p: np.ndarray,
    q: np.ndarray,
    cost_matrix: np.ndarray,
    reg: float = 0.05,
    num_iters: int = 30,
) -> float:
    """Debiased entropic Sinkhorn Divergence S_eps(p, q) = W_eps(p, q) - 0.5*W_eps(p, p) - 0.5*W_eps(q, q)."""
    w_pq, _ = sinkhorn_wasserstein2(p, q, cost_matrix, reg=reg, num_iters=num_iters)
    w_pp, _ = sinkhorn_wasserstein2(p, p, cost_matrix, reg=reg, num_iters=num_iters)
    w_qq, _ = sinkhorn_wasserstein2(q, q, cost_matrix, reg=reg, num_iters=num_iters)
    return float(max(0.0, w_pq - 0.5 * w_pp - 0.5 * w_qq))


def chamfer_distance_torch(
    pred_pts: torch.Tensor,
    gt_pts: torch.Tensor,
    gt_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable 3D Chamfer Distance (B, K, 3) -> (B,)."""
    # Pairwise squared Euclidean distances (B, K_p, K_g)
    dists = torch.cdist(pred_pts, gt_pts, p=2.0) ** 2
    if gt_mask is not None:
        # Mask out inactive ground truth slots cleanly
        mask_f = gt_mask.float()
        has_any = mask_f.sum(dim=-1) > 0
        large = torch.full_like(dists, 1e6)
        masked_dists = torch.where(gt_mask.unsqueeze(1), dists, large)
        d_p2g = masked_dists.min(dim=-1).values.mean(dim=-1)
        d_g2p_all = dists.min(dim=-2).values
        d_g2p = (d_g2p_all * mask_f).sum(dim=-1) / torch.clamp(mask_f.sum(dim=-1), min=1.0)
        cd = torch.where(has_any, d_p2g + d_g2p, torch.zeros_like(d_p2g))
        return cd
    d_p2g = dists.min(dim=-1).values.mean(dim=-1)
    d_g2p = dists.min(dim=-2).values.mean(dim=-1)
    return d_p2g + d_g2p


def chamfer_distance_np(pred_pts: np.ndarray, gt_pts: np.ndarray) -> float:
    """Compute bidirectional Chamfer Distance in meters between two (N, 3) and (M, 3) point sets."""
    if pred_pts.shape[0] == 0 or gt_pts.shape[0] == 0:
        return 0.0
    diff = pred_pts[:, None, :] - gt_pts[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    return float(0.5 * (np.mean(np.min(d, axis=1)) + np.mean(np.min(d, axis=0))))
