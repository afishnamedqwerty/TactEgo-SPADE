"""Section 9: Five Orthogonal KPI Evaluation Metrics for Tactile-SPADE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import numpy as np

from tactile_spade.math_utils import chamfer_distance_np, sinkhorn_divergence_w2


@dataclass
class TactileEstimationFidelityKPIs:
    mpjpe_mm: float
    joint_angle_mae_deg: float
    taxel_pearson_r: float
    pressure_emd: float
    peak_pressure_mae_kpa: float
    contact_f1: float
    contact_iou: float
    chamfer_dist_mm: float
    force_mag_mae_n: float
    force_angle_err_deg: float
    net_wrench_force_err_n: float
    net_wrench_torque_err_nm: float


def compute_tactile_estimation_fidelity(
    pred_q: np.ndarray,               # (N, N_q)
    gt_q: np.ndarray,                 # (N, N_q)
    pred_joint_pos: np.ndarray,       # (N, J, 3) meters
    gt_joint_pos: np.ndarray,         # (N, J, 3) meters
    pred_pressure_pa: np.ndarray,     # (N, N_tax)
    gt_pressure_pa: np.ndarray,       # (N, N_tax)
    pred_contact_mask: np.ndarray,    # (N, K) bool
    gt_contact_mask: np.ndarray,      # (N, K) bool
    pred_contact_pts: np.ndarray,     # (N, K, 3) meters
    gt_contact_pts: np.ndarray,       # (N, K, 3) meters
    pred_forces_3d: np.ndarray,       # (N, K, 3) Newtons
    gt_forces_3d: np.ndarray,         # (N, K, 3) Newtons
    pred_wrench_6d: np.ndarray,       # (N, 6)
    gt_wrench_6d: np.ndarray,         # (N, 6)
) -> TactileEstimationFidelityKPIs:
    """Compute all Group 2 Tactile Estimation Fidelity KPIs from Section 9.2."""
    # 1. Robotic hand pose error: MPJPE (mm) & joint angle MAE (deg)
    mpjpe_mm = float(np.mean(np.linalg.norm(pred_joint_pos - gt_joint_pos, axis=-1)) * 1000.0)
    # Finger joints (indices 6:) in radians -> deg
    sl_j = slice(6, None) if pred_q.shape[-1] > 6 else slice(None)
    joint_angle_mae_deg = float(np.rad2deg(np.mean(np.abs(pred_q[..., sl_j] - gt_q[..., sl_j]))))

    # 2. Pressure map accuracy: Pearson r, debiased Sinkhorn EMD (pad-level 16), peak-pressure MAE (kPa)
    p_flat = pred_pressure_pa.ravel().astype(np.float64)
    g_flat = gt_pressure_pa.ravel().astype(np.float64)
    p_std = float(np.std(p_flat))
    g_std = float(np.std(g_flat))
    if p_std > 1e-8 and g_std > 1e-8:
        pearson_r = float(np.corrcoef(p_flat, g_flat)[0, 1])
    else:
        pearson_r = 1.0 if np.allclose(p_flat, g_flat, atol=1e-3) else 0.0

    # Aggregate into 16 pads for fast EMD computation
    n_pads = 16
    p_pads = pred_pressure_pa.reshape(pred_pressure_pa.shape[0], n_pads, -1).mean(axis=-1)
    g_pads = gt_pressure_pa.reshape(gt_pressure_pa.shape[0], n_pads, -1).mean(axis=-1)
    idx_1d = np.linspace(0.0, 1.0, n_pads)
    cost_16 = (idx_1d[:, None] - idx_1d[None, :]) ** 2
    emds = [
        float(np.sqrt(sinkhorn_divergence_w2(p_pads[i], g_pads[i], cost_16, reg=0.05, num_iters=25)))
        for i in range(min(len(p_pads), 32))
    ]
    pressure_emd = float(np.mean(emds)) if emds else 0.0
    peak_pressure_mae_kpa = float(
        np.mean(np.abs(np.max(pred_pressure_pa, axis=-1) - np.max(gt_pressure_pa, axis=-1))) / 1000.0
    )

    # 3. 3D Contact Localization: Contact F1, IoU, and 3D Chamfer Distance (mm)
    p_m = pred_contact_mask.astype(np.bool_)
    g_m = gt_contact_mask.astype(np.bool_)
    tp = float(np.sum(p_m & g_m))
    fp = float(np.sum(p_m & ~g_m))
    fn = float(np.sum(~p_m & g_m))
    contact_f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-8)
    contact_iou = tp / max(tp + fp + fn, 1e-8)

    cds = []
    for i in range(min(pred_contact_pts.shape[0], 64)):
        ap = pred_contact_pts[i][p_m[i]]
        ag = gt_contact_pts[i][g_m[i]]
        if ap.shape[0] > 0 and ag.shape[0] > 0:
            cds.append(chamfer_distance_np(ap, ag) * 1000.0)
    chamfer_mm = float(np.mean(cds)) if cds else 0.0

    # 4. 3D Force Vector Accuracy: Magnitude MAE (N), Angular Cosine Error (deg), 6D Wrench Error
    p_mag = np.linalg.norm(pred_forces_3d, axis=-1)
    g_mag = np.linalg.norm(gt_forces_3d, axis=-1)
    active = g_m & (g_mag > 1e-3)
    if np.any(active):
        force_mag_mae_n = float(np.mean(np.abs(p_mag[active] - g_mag[active])))
        p_u = pred_forces_3d[active] / np.maximum(p_mag[active, None], 1e-6)
        g_u = gt_forces_3d[active] / np.maximum(g_mag[active, None], 1e-6)
        cos_v = np.clip(np.sum(p_u * g_u, axis=-1), -1.0, 1.0)
        force_angle_err_deg = float(np.mean(np.rad2deg(np.arccos(cos_v))))
    else:
        force_mag_mae_n = float(np.mean(np.abs(p_mag - g_mag)))
        force_angle_err_deg = 0.0

    wrench_diff = np.abs(pred_wrench_6d - gt_wrench_6d)
    net_wrench_force_err_n = float(np.mean(np.linalg.norm(wrench_diff[:, :3], axis=-1)))
    net_wrench_torque_err_nm = float(np.mean(np.linalg.norm(wrench_diff[:, 3:], axis=-1)))

    return TactileEstimationFidelityKPIs(
        mpjpe_mm=mpjpe_mm,
        joint_angle_mae_deg=joint_angle_mae_deg,
        taxel_pearson_r=pearson_r,
        pressure_emd=pressure_emd,
        peak_pressure_mae_kpa=peak_pressure_mae_kpa,
        contact_f1=contact_f1,
        contact_iou=contact_iou,
        chamfer_dist_mm=chamfer_mm,
        force_mag_mae_n=force_mag_mae_n,
        force_angle_err_deg=force_angle_err_deg,
        net_wrench_force_err_n=net_wrench_force_err_n,
        net_wrench_torque_err_nm=net_wrench_torque_err_nm,
    )
