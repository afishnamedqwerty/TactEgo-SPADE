"""Offline adjudication. No model, hint, requested contact or analytic demand as input."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .fixture import DT, HALF, HAND, HORIZON, RADIUS, ROBOT, STEPS, Task, rasterize


@dataclass(frozen=True)
class Verdict:
    success: bool
    event: str
    drop_m: float
    peak_pad_mean_pa: float
    peak_vertex_pa: float
    max_force_residual_n: float
    max_moment_residual_nm: float
    max_raster_moment_error_nm: float


def evaluate(task: Task, trace) -> Verdict:
    """Check Newton-Euler balance in world coordinates at the COM at each Euler step."""
    if not all(np.isfinite(x).all() for x in trace.values()):
        raise ValueError("nonfinite trace")
    n = HORIZON * STEPS
    q, u = trace["state"], trace["accepted_nm"]
    h, support = trace["hand_wrench"], trace["support_wrench"]
    press, vertex = trace["pressure_pa"], trace["vertex_force_n"]
    edges = trace["edges"]
    if (q.shape != (n+1, 17) or u.shape != (HORIZON, 2) or h.shape != (n, 6)
            or support.shape != h.shape or press.shape != (n, 8)
            or vertex.shape != (n, 16, 3) or edges.ndim != 2 or edges.shape[1] != 16
            or not np.array_equal(trace["time_s"], np.arange(n+1)*DT)
            or not np.array_equal(trace["shaft_nm"], u.repeat(STEPS, axis=0))
            or not np.allclose(trace["effort_n"], trace["shaft_nm"]/RADIUS)
            or np.any(np.abs(trace["effort_n"]) > ROBOT.tau_max + 1e-7)
            or np.any(u < 0) or not np.allclose(np.linalg.norm(q[:, 5:9], axis=1), 1)):
        raise ValueError("invalid ledger")
    start = task.withdrawal
    if not support[:start, 2].any() or support[start:].any():
        raise ValueError("support timing mismatch")
    if (not np.isin(edges[:, 1], [0, 1, 3]).all()
            or not np.isin(edges[:, 0], np.arange(n)).all() or (edges[:, 14] > 1e-8).any()
            or (edges[:, -1] <= 0).any()):
        raise ValueError("unsupported contact")
    ticks = edges[:, 0].astype(int)
    rotations = Rotation.from_quat(q[ticks][:, [6, 7, 8, 5]])
    object_points = rotations.apply(edges[:, 8:11]) + q[ticks, 2:5]
    partner = edges[:, 1].astype(int)
    centers = np.zeros_like(object_points)
    centers[partner == 3, 2] = -.023
    for i, joint in enumerate(ROBOT.joints):
        match = partner == i
        centers[match] = joint.origin_xyz + q[ticks[match], i, None] * joint.axis
    if (not np.allclose(object_points, edges[:, 2:5], atol=1e-7)
            or not np.allclose(centers + edges[:, 5:8], edges[:, 2:5], atol=1e-7)
            or (np.abs(edges[:, 8:11]) > HALF + .001).any()):
        raise ValueError("unregistered contact anchors")
    reconstructed, forces, graph = rasterize(edges, n)
    if (not np.allclose(trace["contact_graph_n"], graph)
            or not np.allclose(press, reconstructed) or not np.allclose(vertex, forces)
            or not np.allclose(vertex[:, 8:].sum(1), h[:, :3])):
        raise ValueError("field inconsistent with contacts")

    s = task.scene
    m, d = s.mass_kg, s.com_x_m
    rot = Rotation.from_quat(q[:-1, [6, 7, 8, 5]])
    omega = q[:-1, 14:17]  # free joint angular velocity in body frame
    acceleration = np.diff(q[:, 11:17], axis=0) / DT
    alpha = acceleration[:, 3:]
    offset = np.array([d, 0, 0])
    com_acc = acceleration[:, :3] + rot.apply(
        np.cross(alpha, offset) + np.cross(omega, np.cross(omega, offset)))
    inertia = m / 6 * (HALF @ HALF - HALF**2) + m * np.array([0., d*d, d*d])
    required = rot.apply(alpha * inertia + np.cross(omega, omega * inertia))
    loads = h + support
    loads[:, 2] -= m * HAND.gravity_m_s2
    loads[start:, 4] += s.external_torque_y_nm
    force_err = np.linalg.norm(com_acc*m - loads[:, :3], axis=1).max()
    moment_err = np.linalg.norm(required - loads[:, 3:], axis=1).max()
    if force_err > 1e-4 or moment_err > 1e-5:
        raise ValueError(f"balance residual {force_err:g} N, {moment_err:g} Nm")
    corners = (2 * np.indices((2, 2, 2)).reshape(3, 8).T - 1) * HALF
    arms = np.einsum("tij,vj->tvi", rot.as_matrix(), corners - offset)
    integrated = np.cross(arms, vertex[:, 8:]).sum(1)
    error = np.linalg.norm(integrated - h[:, 3:], axis=1).max()

    # This experiment constrains pad MEANS. A peak-cap experiment needs a calibrated skin.
    peak = press.reshape(n, 2, 4).mean(2).max()
    drop = -q[start:, 4].min()
    lost = np.linalg.norm(q[start:, 2:5], axis=1).max() > .002 or rot[start:].magnitude().max() > .08
    limits = ((q[:, :2] > ROBOT.q_max).any() or (q[:, :2] < ROBOT.q_min).any()
              or (np.abs(q[:, 9:11]) > [j.velocity for j in ROBOT.joints]).any())
    event = ("drive_limit" if limits else "lost_pose" if lost else
             "mean_overload" if peak > HAND.pressure_limit_pa else "hold")
    return Verdict(event == "hold", event, float(drop), float(peak), float(press.max()),
                   float(force_err), float(moment_err), float(error))
