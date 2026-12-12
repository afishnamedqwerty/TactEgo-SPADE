"""Stage 2B.2: Object Inverse Dynamics — Recovering Required 6D Wrench & Tangential Shear Hypotheses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from tactile_spade.math_utils import so3_log


@dataclass
class PhysicsHypothesis:
    mass_kg: float
    inertia_diag: np.ndarray   # (3,) kg*m^2 in body frame
    mu_static: float
    mu_dynamic: float


def estimate_inertia_diagonal(
    shape: str, extents: Tuple[float, float, float], mass_kg: float
) -> np.ndarray:
    """Analytical principal moments of inertia for canonical object primitives."""
    ex, ey, ez = float(extents[0]), float(extents[1]), float(extents[2])
    if shape == "sphere":
        val = 0.4 * mass_kg * (ex ** 2)
        return np.array([val, val, val], dtype=np.float64)
    if shape in ("cylinder", "thin_cup"):
        ixx = (1.0 / 12.0) * mass_kg * (3.0 * ex ** 2 + ez ** 2)
        izz = 0.5 * mass_kg * (ex ** 2)
        return np.array([ixx, ixx, izz], dtype=np.float64)
    # Box
    ixx = (1.0 / 12.0) * mass_kg * (ey ** 2 + ez ** 2)
    iyy = (1.0 / 12.0) * mass_kg * (ex ** 2 + ez ** 2)
    izz = (1.0 / 12.0) * mass_kg * (ex ** 2 + ey ** 2)
    return np.array([ixx, iyy, izz], dtype=np.float64)


def compute_object_kinematics_world(
    object_T_world: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute world-frame linear vel, linear accel, angular vel, and angular accel from (T, 4, 4) poses."""
    T = object_T_world.shape[0]
    pos = object_T_world[:, :3, 3].astype(np.float64)
    R = object_T_world[:, :3, :3].astype(np.float64)

    v_lin = np.gradient(pos, dt, axis=0)
    a_lin = np.gradient(v_lin, dt, axis=0)

    omega = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        if t == 0:
            dR = R[min(1, T - 1)] @ R[0].T
            omega[t] = so3_log(dR) / max(dt, 1e-5)
        elif t == T - 1:
            dR = R[T - 1] @ R[max(0, T - 2)].T
            omega[t] = so3_log(dR) / max(dt, 1e-5)
        else:
            dR = R[t + 1] @ R[t - 1].T
            omega[t] = so3_log(dR) / max(2.0 * dt, 1e-5)

    alpha = np.gradient(omega, dt, axis=0)
    return v_lin, a_lin, omega, alpha


def compute_required_object_wrench(
    object_T_world: np.ndarray,
    dt: float,
    hypothesis: PhysicsHypothesis,
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
) -> np.ndarray:
    """Newton-Euler inverse dynamics yielding required physical 6D object wrench w_dyn(psi) in world frame.

    w_dyn = [ m_o (a_lin - g) ;  I_world * alpha + omega x (I_world * omega) ] in R^{T x 6}
    """
    T = object_T_world.shape[0]
    g = np.asarray(gravity, dtype=np.float64)
    _, a_lin, omega, alpha = compute_object_kinematics_world(object_T_world, dt)

    I_body = np.diag(hypothesis.inertia_diag.astype(np.float64))
    wrenches = np.zeros((T, 6), dtype=np.float64)

    for t in range(T):
        R = object_T_world[t, :3, :3].astype(np.float64)
        I_w = R @ I_body @ R.T
        f_req = hypothesis.mass_kg * (a_lin[t] - g)
        m_req = I_w @ alpha[t] + np.cross(omega[t], I_w @ omega[t])
        wrenches[t, :3] = f_req
        wrenches[t, 3:] = m_req

    return wrenches.astype(np.float32)


def generate_physics_hypothesis_grid(
    shape: str,
    extents: Tuple[float, float, float],
    masses: List[float],
    mus: List[float],
) -> List[PhysicsHypothesis]:
    """Generate discrete bracket of physically plausible mass-friction hypotheses psi in Psi."""
    hyps: List[PhysicsHypothesis] = []
    for m in masses:
        inertia = estimate_inertia_diagonal(shape, extents, m)
        for mu in mus:
            hyps.append(
                PhysicsHypothesis(
                    mass_kg=float(m),
                    inertia_diag=inertia,
                    mu_static=float(mu),
                    mu_dynamic=float(mu * 0.85),
                )
            )
    return hyps
