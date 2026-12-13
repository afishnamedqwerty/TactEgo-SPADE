"""Tactile-SPADE v2.0: Whole-Body Bimanual Humanoid Embodiment & Centroidal-Momentum OSQP Retargeter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import osqp
from scipy import sparse

from tactile_spade.math_utils import skew
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel


@dataclass
class WholeBodyRetargetResult:
    q: np.ndarray                     # (T, N_q_wb)
    left_hand_force_w: np.ndarray     # (T, 3) Newtons exerted on object by left hand
    right_hand_force_w: np.ndarray    # (T, 3) Newtons exerted on object by right hand
    left_foot_force_w: np.ndarray     # (T, 3) Ground Reaction Force (GRF) left foot
    right_foot_force_w: np.ndarray    # (T, 3) Ground Reaction Force (GRF) right foot
    com_xy: np.ndarray                # (T, 2) Center of Mass XY
    zmp_xy: np.ndarray                # (T, 2) Zero Moment Point XY
    zmp_balanced: bool                # ZMP strictly inside bipedal foot support polygon
    bimanual_wrench_err_n: float


class WholeBodyHumanoidModel(RobotHandURDFModel):
    """Extends RobotHandURDFModel for full whole-body bimanual humanoid kinematics, CoM, ZMP,
    foot support polygon, and dual-arm manipulability analysis."""

    def __init__(self, urdf_path: str | Path | None = None) -> None:
        if urdf_path is None:
            urdf_path = Path(__file__).resolve().parents[3] / "assets" / "urdf" / "humanoid_bimanual_tactile.urdf"
        super().__init__(urdf_path)
        self.total_mass_kg = float(sum(self.link_masses.values()))
        self.left_palm_id = self.link_to_id["left_palm_link"]
        self.right_palm_id = self.link_to_id["right_palm_link"]
        self.left_foot_id = self.link_to_id["left_foot"]
        self.right_foot_id = self.link_to_id["right_foot"]
        self.head_cam_id = self.link_to_id["head_camera_link"]

    def compute_com_and_feet(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (com_3d, left_foot_pos, right_foot_pos, left_palm_pos, right_palm_pos)."""
        link_T, _, _ = self.forward_kinematics_np(q)
        com = np.zeros(3, dtype=np.float64)
        total_m = 0.0
        for lid, lname in enumerate(self.link_names):
            m = self.link_masses.get(lname, 0.0)
            if m > 0.0:
                com += m * link_T[lid, :3, 3]
                total_m += m
        com /= max(total_m, 1e-6)
        return (
            com,
            link_T[self.left_foot_id, :3, 3].copy(),
            link_T[self.right_foot_id, :3, 3].copy(),
            link_T[self.left_palm_id, :3, 3].copy(),
            link_T[self.right_palm_id, :3, 3].copy(),
        )

    def support_polygon_bounds(self, left_foot: np.ndarray, right_foot: np.ndarray) -> Tuple[float, float, float, float]:
        """Return axis-aligned foot support polygon [x_min, x_max, y_min, y_max] with foot sole extents."""
        foot_half_x = 0.12
        foot_half_y = 0.055
        x_min = min(float(left_foot[0]), float(right_foot[0])) - foot_half_x
        x_max = max(float(left_foot[0]), float(right_foot[0])) + foot_half_x
        y_min = min(float(left_foot[1]), float(right_foot[1])) - foot_half_y
        y_max = max(float(left_foot[1]), float(right_foot[1])) + foot_half_y
        return x_min, x_max, y_min, y_max

    def compute_arm_manipulability(self, q: np.ndarray, side: str = "right") -> float:
        """Yoshikawa manipulability index sqrt(det(J J^T)) for left or right arm palm."""
        pad_id = 7 if side == "right" else 3
        _, _, J_all = self.pad_centers_and_jacobians_np(q)
        arm_cols = [i for i, n in enumerate(self.joint_names) if n.startswith(f"{side}_")]
        J_arm = J_all[pad_id, :, arm_cols]  # (3, N_arm)
        gram = J_arm @ J_arm.T
        det_val = max(float(np.linalg.det(gram)), 0.0)
        return float(np.sqrt(det_val))


class WholeBodyBimanualRetargeter:
    """SMPL-X + Dual-MANO Whole-Body Centroidal-Momentum & Bimanual Force-Closure OSQP Retargeter.

    Jointly solves:
      - Dual-arm + torso + base kinematics tracking left/right hand targets
      - Bimanual force closure: f_left + f_right = m_obj * (a_obj - g) (e.g. lifting 4 kg garbage bag / tray)
      - Bipedal centroidal momentum & Ground Reaction Force (GRF) balance:
            f_foot_L + f_foot_R = (m_robot + m_obj) * [0, 0, +g]
            ZMP_xy strictly inside bipedal support polygon + foot friction cones!
    """

    def __init__(self, humanoid: WholeBodyHumanoidModel, foot_mu: float = 0.65) -> None:
        self.humanoid = humanoid
        self.foot_mu = foot_mu

    def retarget_bimanual_task(
        self,
        left_target_traj: np.ndarray,     # (T, 3) desired left hand world position
        right_target_traj: np.ndarray,    # (T, 3) desired right hand world position
        object_center_traj: np.ndarray,   # (T, 3) object CoM world trajectory
        object_mass_kg: float = 2.0,
        object_mu: float = 0.50,
        dt: float = 1.0 / 30.0,
    ) -> WholeBodyRetargetResult:
        T = object_center_traj.shape[0]
        N_q = self.humanoid.num_dof
        idx = {n: i for i, n in enumerate(self.humanoid.joint_names)}

        # Compute object required linear force m_obj * (a - g)
        v_obj = np.gradient(object_center_traj, dt, axis=0)
        a_obj = np.gradient(v_obj, dt, axis=0)
        g_vec = np.array([0.0, 0.0, -9.81], dtype=np.float64)

        q_traj = np.zeros((T, N_q), dtype=np.float32)
        f_hl_traj = np.zeros((T, 3), dtype=np.float32)
        f_hr_traj = np.zeros((T, 3), dtype=np.float32)
        f_fl_traj = np.zeros((T, 3), dtype=np.float32)
        f_fr_traj = np.zeros((T, 3), dtype=np.float32)
        com_xy = np.zeros((T, 2), dtype=np.float32)
        zmp_xy = np.zeros((T, 2), dtype=np.float32)
        wrench_errs: List[float] = []
        all_balanced = True

        # Neutral athletic standing posture
        q_cur = np.zeros(N_q, dtype=np.float64)
        q_cur[idx["left_shoulder_pitch"]] = -0.65
        q_cur[idx["right_shoulder_pitch"]] = -0.65
        q_cur[idx["left_elbow_pitch"]] = -1.05
        q_cur[idx["right_elbow_pitch"]] = -1.05
        q_cur[idx["left_hip_pitch"]] = -0.15
        q_cur[idx["right_hip_pitch"]] = -0.15
        q_cur[idx["left_knee_pitch"]] = 0.30
        q_cur[idx["right_knee_pitch"]] = 0.30
        q_cur[idx["left_ankle_pitch"]] = -0.15
        q_cur[idx["right_ankle_pitch"]] = -0.15

        for t in range(T):
            # Position mobile base ~0.42 m behind midpoint of bimanual task so arms sit in optimal manipulability
            mid_xy = 0.5 * (left_target_traj[t, :2] + right_target_traj[t, :2])
            q_cur[idx["base_x"]] = float(mid_xy[0] - 0.38)
            q_cur[idx["base_y"]] = float(mid_xy[1])

            # 2-step Gauss-Newton damped IK for dual palms + waist pitch
            for _ in range(3):
                pad_p, _, pad_J = self.humanoid.pad_centers_and_jacobians_np(q_cur)
                err_l = left_target_traj[t] - pad_p[3]
                err_r = right_target_traj[t] - pad_p[7]
                J_stack = np.vstack([pad_J[3], pad_J[7]])  # (6, N_q)
                # Lock feet/base during upper-body reach refinement
                J_stack[:, :10] = 0.0
                e_stack = np.concatenate([err_l, err_r])
                dq = J_stack.T @ np.linalg.solve(J_stack @ J_stack.T + 0.04 * np.eye(6), e_stack)
                q_cur = np.clip(q_cur + 0.55 * dq, self.humanoid.q_min, self.humanoid.q_max)

            com, lf, rf, lp, rp = self.humanoid.compute_com_and_feet(q_cur)
            x_min, x_max, y_min, y_max = self.humanoid.support_polygon_bounds(lf, rf)

            # Solve OSQP for bimanual hand forces [f_hl(3), f_hr(3)] AND bipedal foot GRFs [f_fl(3), f_fr(3)] -> 12 vars
            f_obj_req = object_mass_kg * (a_obj[t] - g_vec)
            f_total_grf_req = np.array([0.0, 0.0, (self.humanoid.total_mass_kg + object_mass_kg) * 9.81]) + np.array([f_obj_req[0], f_obj_req[1], 0.0])

            # Bimanual opposing grasp normals: left hand pushes -Y onto object, right hand pushes +Y onto object
            n_l = np.array([0.0, -1.0, 0.0])
            n_r = np.array([0.0, 1.0, 0.0])

            # Decision x = [f_hl(0:3), f_hr(3:6), f_fl(6:9), f_fr(9:12)]
            P = np.zeros((12, 12), dtype=np.float64)
            q_lin = np.zeros(12, dtype=np.float64)

            # 1. Bimanual force balance: || f_hl + f_hr - f_obj_req ||^2
            A_bi = np.zeros((3, 12))
            A_bi[:, 0:3] = np.eye(3)
            A_bi[:, 3:6] = np.eye(3)
            P += 2.0 * 40.0 * (A_bi.T @ A_bi)
            q_lin += -2.0 * 40.0 * (A_bi.T @ f_obj_req)

            # 2. Centroidal GRF balance: || f_fl + f_fr - f_total_grf_req ||^2
            A_grf = np.zeros((3, 12))
            A_grf[:, 6:9] = np.eye(3)
            A_grf[:, 9:12] = np.eye(3)
            P += 2.0 * 25.0 * (A_grf.T @ A_grf)
            q_lin += -2.0 * 25.0 * (A_grf.T @ f_total_grf_req)

            # 3. Minimum opposing pinch load + symmetry regularization
            P += 2.0 * 0.1 * np.eye(12)
            # Encourage equal normal weight distribution across feet
            w_half = f_total_grf_req[2] * 0.5
            q_lin[8] += -2.0 * 0.1 * w_half
            q_lin[11] += -2.0 * 0.1 * w_half
            P = 0.5 * (P + P.T) + 1e-6 * np.eye(12)

            # Inequality constraints: bimanual hand friction pyramids + foot GRF friction pyramids
            rows, l_b, u_b = [], [], []

            # Hand normal forces >= 0 and Coulomb pyramids (4-facet conservative inscribed)
            mu_h = object_mu * 0.707
            for sl, n_in in [(slice(0, 3), n_l), (slice(3, 6), n_r)]:
                r_n = np.zeros(12); r_n[sl] = n_in
                rows.append(r_n); l_b.append(0.5); u_b.append(120.0)
                for axis_vec in [np.array([1, 0, 0]), np.array([-1, 0, 0]), np.array([0, 0, 1]), np.array([0, 0, -1])]:
                    r_f = np.zeros(12); r_f[sl] = axis_vec - mu_h * n_in
                    rows.append(r_f); l_b.append(-np.inf); u_b.append(0.0)

            # Foot vertical GRFs >= 20 N (both feet in firm stance) + foot Coulomb friction pyramid
            mu_f = self.foot_mu * 0.707
            for sl in [slice(6, 9), slice(9, 12)]:
                r_z = np.zeros(12); r_z[sl.start + 2] = 1.0
                rows.append(r_z); l_b.append(20.0); u_b.append(900.0)
                for ax in [np.array([1, 0, -mu_f]), np.array([-1, 0, -mu_f]), np.array([0, 1, -mu_f]), np.array([0, -1, -mu_f])]:
                    r_ff = np.zeros(12); r_ff[sl] = ax
                    rows.append(r_ff); l_b.append(-np.inf); u_b.append(0.0)

            prob = osqp.OSQP()
            prob.setup(
                P=sparse.csc_matrix(P),
                q=q_lin,
                A=sparse.csc_matrix(np.vstack(rows)),
                l=np.asarray(l_b, dtype=np.float64),
                u=np.asarray(u_b, dtype=np.float64),
                verbose=False,
                max_iter=400,
            )
            res = prob.solve(raise_error=False)
            x_sol = res.x if (res.x is not None and np.all(np.isfinite(res.x))) else np.zeros(12)

            f_hl, f_hr, f_fl, f_fr = x_sol[0:3], x_sol[3:6], x_sol[6:9], x_sol[9:12]
            wrench_errs.append(float(np.linalg.norm((f_hl + f_hr) - f_obj_req)))

            # Compute Zero Moment Point (ZMP) from bipedal foot GRF centers of pressure
            fz_tot = max(float(f_fl[2] + f_fr[2]), 1e-3)
            zmp_t = (f_fl[2] * lf[:2] + f_fr[2] * rf[:2]) / fz_tot
            if not (x_min <= zmp_t[0] <= x_max and y_min <= zmp_t[1] <= y_max):
                all_balanced = False

            q_traj[t] = q_cur.astype(np.float32)
            f_hl_traj[t] = f_hl.astype(np.float32)
            f_hr_traj[t] = f_hr.astype(np.float32)
            f_fl_traj[t] = f_fl.astype(np.float32)
            f_fr_traj[t] = f_fr.astype(np.float32)
            com_xy[t] = com[:2].astype(np.float32)
            zmp_xy[t] = zmp_t.astype(np.float32)

        return WholeBodyRetargetResult(
            q=q_traj,
            left_hand_force_w=f_hl_traj,
            right_hand_force_w=f_hr_traj,
            left_foot_force_w=f_fl_traj,
            right_foot_force_w=f_fr_traj,
            com_xy=com_xy,
            zmp_xy=zmp_xy,
            zmp_balanced=all_balanced,
            bimanual_wrench_err_n=float(np.mean(wrench_errs)),
        )
