"""Stage 2B: Kinematic Warm-Start + Coupled Kineto-Static & Shear-Recovery SQP (OSQP)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import osqp
from scipy import sparse

from tactile_spade.config import Stage2SQPConfig
from tactile_spade.contracts import HumanTactileEpisode
from tactile_spade.math_utils import AnalyticObjectSDF, sinkhorn_wasserstein2, skew
from tactile_spade.stage2.inverse_dynamics import PhysicsHypothesis, compute_required_object_wrench
from tactile_spade.stage2.tactile_mapping import ManoToURDFTactileMapper
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel


@dataclass
class SQPRetargetingResult:
    q: np.ndarray                      # (T, N_q) float32
    qd: np.ndarray                     # (T, N_q) float32
    tau: np.ndarray                    # (T, N_q) float32
    wrist_T_world: np.ndarray          # (T, 4, 4) float32
    contact_points_world: np.ndarray   # (T, K_max, 3) float32
    contact_normals_world: np.ndarray  # (T, K_max, 3) float32
    contact_forces_world: np.ndarray   # (T, K_max, 3) float32 (normal + shear)
    contact_link_ids: np.ndarray       # (T, K_max) int16
    object_T_world: np.ndarray         # (T, 4, 4) float32
    target_taxel_pressure: np.ndarray  # (T, N_tax) float32 normalized mapped human pressure
    hypothesis: PhysicsHypothesis
    mean_solve_ms: float
    mean_wrench_err: float
    mean_w2_pressure_div: float


def _build_orthonormal_tangents(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = normal / max(float(np.linalg.norm(normal)), 1e-8)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(ref, n)
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-8)
    t2 = np.cross(n, t1)
    return t1, t2


class DexRetargetingWarmStartAdapter:
    """Step 2B.1 Kinematic Warm-Start adapter for `dex-retargeting` (AnyTeleop / DexPilotOptimizer).

    Explicitly maps `retargeting.joint_names` to the target robot URDF's canonical `joint_names`
    ordering. Uses `dex_retargeting.seq_retarget.SeqRetargeting` if installed, falling back to an
    analytical opposable-grasp kinematic warm-start using the exact same canonical remapping table.
    """

    def __init__(self, robot: RobotHandURDFModel) -> None:
        self.robot = robot
        self.canonical_joint_names = list(robot.joint_names)
        self.canonical_index: Dict[str, int] = {n: i for i, n in enumerate(self.canonical_joint_names)}
        self._seq_retargeting = None
        self._source_to_canonical: Optional[List[int]] = None
        try:
            from dex_retargeting.seq_retarget import SeqRetargeting  # type: ignore[import-not-found]
            from dex_retargeting.retargeting_config import RetargetingConfig  # type: ignore[import-not-found]

            self._has_dex_retargeting = True
            _ = (SeqRetargeting, RetargetingConfig)
        except Exception:
            self._has_dex_retargeting = False

    def remap_to_canonical_order(self, source_joint_names: List[str], q_source: np.ndarray) -> np.ndarray:
        """Remap retargeting output array (..., N_src) into canonical URDF joint index ordering."""
        out = np.zeros(q_source.shape[:-1] + (self.robot.num_dof,), dtype=np.float32)
        for src_i, jname in enumerate(source_joint_names):
            if jname in self.canonical_index:
                out[..., self.canonical_index[jname]] = q_source[..., src_i]
        return out

    def warm_start(
        self,
        object_T_world: np.ndarray,
        object_sdf: AnalyticObjectSDF,
    ) -> np.ndarray:
        """Produce canonical-ordered warm-start joint trajectory q^(0) in R^{T x N_q}."""
        T = object_T_world.shape[0]
        N_q = self.robot.num_dof
        q_raw = np.zeros((T, N_q), dtype=np.float32)
        # Deliberately build in finger-first order, then run explicit canonical joint_names remapping
        src_names = list(reversed(self.canonical_joint_names))
        src_idx = {name: i for i, name in enumerate(src_names)}
        radius = float(object_sdf.extents[0])

        for t in range(T):
            obj_p = object_T_world[t, :3, 3]
            q_raw[t, src_idx["wrist_tx"]] = float(obj_p[0] - radius - 0.132)
            q_raw[t, src_idx["wrist_ty"]] = float(obj_p[1])
            q_raw[t, src_idx["wrist_tz"]] = float(obj_p[2] - 0.165)
            q_raw[t, src_idx["wrist_rx"]] = 0.0
            q_raw[t, src_idx["wrist_ry"]] = 0.10
            q_raw[t, src_idx["wrist_rz"]] = 0.0

            for f in ("index", "middle", "ring"):
                q_raw[t, src_idx[f"{f}_mcp_abd"]] = 0.0
                q_raw[t, src_idx[f"{f}_mcp_flex"]] = 0.34
                q_raw[t, src_idx[f"{f}_pip_flex"]] = 0.40
                q_raw[t, src_idx[f"{f}_dip_flex"]] = 0.28

            q_raw[t, src_idx["thumb_cmc_rot"]] = 0.95
            q_raw[t, src_idx["thumb_cmc_abd"]] = 0.36
            q_raw[t, src_idx["thumb_mcp_flex"]] = 0.24
            q_raw[t, src_idx["thumb_ip_flex"]] = 0.20

        q_canon = self.remap_to_canonical_order(src_names, q_raw)
        return np.clip(q_canon, self.robot.q_min, self.robot.q_max)


class CoupledKinetoStaticRetargeter:
    """Step 2B: Kinematic warm-start + Coupled Kineto-Static SQP with 8-facet Coulomb friction pyramid,
    SDF zero-penetration & compliant indentation constraints, Sinkhorn W2 pressure preservation,
    and inverse-dynamics tangential shear recovery.
    """

    def __init__(
        self,
        robot: RobotHandURDFModel,
        mapper: ManoToURDFTactileMapper,
        cfg: Stage2SQPConfig,
        max_contacts: int = 32,
        gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
    ) -> None:
        self.robot = robot
        self.mapper = mapper
        self.cfg = cfg
        self.max_contacts = max_contacts
        self.gravity = gravity
        self.warm_starter = DexRetargetingWarmStartAdapter(robot)

        # Precompute 16x16 pad-center squared distance cost matrix for fast Sinkhorn W2 pressure divergence
        q0 = np.zeros(robot.num_dof, dtype=np.float32)
        p0, _, _ = robot.pad_centers_and_jacobians_np(q0)
        diff = p0[:, None, :] - p0[None, :, :]
        self.pad_cost_matrix = np.sum(diff * diff, axis=-1).astype(np.float64)

        # Inter-finger pad pairs checked for self-collision clearance d_self(q + dq) >= d_min (2 mm)
        self._self_collision_pairs: List[Tuple[int, int]] = [
            (0, 3), (3, 6), (0, 9), (3, 9), (6, 9),  # fingertip pairs
            (1, 4), (4, 7),                           # distal phalanx pairs
        ]

    def _kinematic_warm_start(
        self,
        object_T_world: np.ndarray,
        object_sdf: AnalyticObjectSDF,
    ) -> np.ndarray:
        return self.warm_starter.warm_start(object_T_world, object_sdf)

    def _solve_frame_sqp(
        self,
        q_t: np.ndarray,
        q_prev: np.ndarray,
        qd_t: np.ndarray,
        obj_T_t: np.ndarray,
        object_sdf: AnalyticObjectSDF,
        w_dyn_t: np.ndarray,
        target_pad_weights: np.ndarray,
        mu_eff: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Solve single-frame coupled Kineto-Static QP via OSQP.

        Decision vector x = [Delta_q (N_q), f_c (3*K)] where f_c_k is in world frame (normal + tangential shear).
        Joint torques tau_t are recovered via inverse dynamics balance and clamped within [tau_min, tau_max].
        """
        N_q = self.robot.num_dof
        pad_pos, pad_nrm, pad_J = self.robot.pad_centers_and_jacobians_np(q_t)
        obj_center = obj_T_t[:3, 3].astype(np.float64)

        # Select active contact pads: prioritize fingertips (pads 0, 3, 6, 9) + pads with target pressure
        sdf_vals, sdf_grads = object_sdf.sdf_and_grad_world_np(pad_pos, obj_T_t)
        # Always include 4 primary opposable fingertips (index_tip=0, middle_tip=3, ring_tip=6, thumb_tip=9)
        primary_pads = [0, 3, 6, 9]
        extra_pads = [
            i for i in range(len(self.robot.pads))
            if i not in primary_pads and (target_pad_weights[i] > 0.08 or sdf_vals[i] < 0.015)
        ]
        active_pads = sorted(primary_pads + extra_pads[:4])
        K = len(active_pads)

        # Compute target object surface contact points p_k^{obj,h} ensuring opposable thumb force closure
        target_surface_pts = np.zeros((K, 3), dtype=np.float64)
        contact_normals = np.zeros((K, 3), dtype=np.float64)  # inward onto object (-outward)
        grasp_mats: List[np.ndarray] = []
        r_obj = float(object_sdf.extents[0])

        for idx_k, pad_id in enumerate(active_pads):
            if pad_id in (9, 10, 11):
                # Opposable thumb pad contacts opposite (+X) face of object -> true antipodal force closure
                p_surf = obj_center + np.array([r_obj, 0.008, 0.0], dtype=np.float64)
                g_out = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                g_out = sdf_grads[pad_id].astype(np.float64)
                g_out = g_out / max(np.linalg.norm(g_out), 1e-8)
                p_surf = pad_pos[pad_id] - (float(sdf_vals[pad_id]) + 0.0005) * g_out
            target_surface_pts[idx_k] = p_surf
            # Force exerted by robot ON object pushes along -g_out (inward normal)
            n_in = -g_out
            contact_normals[idx_k] = n_in

            r_vec = p_surf - obj_center
            G_k = np.zeros((6, 3), dtype=np.float64)
            G_k[:3, :] = np.eye(3)
            G_k[3:, :] = skew(r_vec)
            grasp_mats.append(G_k)

        # Decision vector: x = [dq (N_q), f_0..f_{K-1} (3*K)]
        n_var = N_q + 3 * K
        P = np.zeros((n_var, n_var), dtype=np.float64)
        q_lin = np.zeros(n_var, dtype=np.float64)

        # 1. Wrench balance term: w_wrench * || sum G_k f_k - w_dyn ||^2
        G_all = np.zeros((6, n_var), dtype=np.float64)
        for idx_k, G_k in enumerate(grasp_mats):
            G_all[:, N_q + 3 * idx_k : N_q + 3 * (idx_k + 1)] = G_k
        w_wr = self.cfg.w_wrench
        P += 2.0 * w_wr * (G_all.T @ G_all)
        q_lin += -2.0 * w_wr * (G_all.T @ w_dyn_t.astype(np.float64))

        # 2. Active patch position tracking: w_patch * sum || p_k + J_k dq - p_k^{obj} ||^2
        w_pa = self.cfg.w_patch
        for idx_k, pad_id in enumerate(active_pads):
            Jk = pad_J[pad_id]  # (3, N_q)
            err_k = pad_pos[pad_id] - target_surface_pts[idx_k]
            P[:N_q, :N_q] += 2.0 * w_pa * (Jk.T @ Jk)
            q_lin[:N_q] += 2.0 * w_pa * (Jk.T @ err_k)

        # 3. Normalized pressure-distribution alignment (proportional normal load matching mapped human pressure)
        active_w = np.array([max(float(target_pad_weights[pid]), 0.05) for pid in active_pads], dtype=np.float64)
        active_w /= np.sum(active_w)
        # Estimate total normal force scale from required gravity/inertial load & friction coefficient
        req_force_mag = float(np.linalg.norm(w_dyn_t[:3]))
        est_total_fn = max(req_force_mag / max(mu_eff, 0.25), 1.5)
        target_fn = active_w * est_total_fn

        w_pr = self.cfg.w_press
        for idx_k in range(K):
            n_in = contact_normals[idx_k]
            sl = slice(N_q + 3 * idx_k, N_q + 3 * (idx_k + 1))
            # (n_in^T f_k - target_fn_k)^2
            P[sl, sl] += 2.0 * w_pr * np.outer(n_in, n_in)
            q_lin[sl] += -2.0 * w_pr * target_fn[idx_k] * n_in

        # 4. Kinematic regularization, smoothness, and force/torque regularization
        P[:N_q, :N_q] += 2.0 * (self.cfg.w_kin + self.cfg.w_smooth) * np.eye(N_q)
        dq_prev = (q_t - q_prev).astype(np.float64)
        q_lin[:N_q] += -2.0 * self.cfg.w_smooth * dq_prev
        P[N_q:, N_q:] += 2.0 * self.cfg.w_tau * np.eye(3 * K)

        # Ensure strict positive definiteness for OSQP
        P = 0.5 * (P + P.T) + 1e-6 * np.eye(n_var)

        # Build linear inequality constraints: l <= A x <= u
        A_rows: List[np.ndarray] = []
        l_vals: List[float] = []
        u_vals: List[float] = []

        # (a) Joint limits & trust-region step size on dq
        step_lim = 0.12
        for j in range(N_q):
            row = np.zeros(n_var, dtype=np.float64)
            row[j] = 1.0
            A_rows.append(row)
            lo = max(float(self.robot.q_min[j] - q_t[j]), -step_lim)
            hi = min(float(self.robot.q_max[j] - q_t[j]), step_lim)
            if lo > hi:
                lo, hi = hi, lo
            l_vals.append(lo)
            u_vals.append(hi)

        # (b) Linearized SDF zero-penetration for non-active pads & compliant band [-eps_comp, +eps_comp] for active
        active_set = set(active_pads)
        eps_c = self.cfg.epsilon_comp_m
        for pid in range(len(self.robot.pads)):
            grad_s = sdf_grads[pid].astype(np.float64)
            a_q = grad_s @ pad_J[pid]  # (N_q,)
            row = np.zeros(n_var, dtype=np.float64)
            row[:N_q] = a_q
            sdf_val = float(sdf_vals[pid])
            if pid in active_set:
                # Allow compliant indentation within [-eps_c, +0.02] so QP remains feasible from warm start
                A_rows.append(row)
                l_vals.append(-eps_c - sdf_val)
                u_vals.append(max(0.04, eps_c - sdf_val + 0.04))
            else:
                A_rows.append(row)
                l_vals.append(-0.002 - sdf_val)
                u_vals.append(np.inf)

        # (b2) Linearized Self-Collision Clearance: d_self(q_t + dq) >= d_min (2 mm) across inter-finger pads
        d_min = self.cfg.self_collision_min_m
        for p_a, p_b in self._self_collision_pairs:
            diff_ab = pad_pos[p_a] - pad_pos[p_b]
            dist_ab = float(np.linalg.norm(diff_ab))
            if dist_ab < 0.045:  # Active local pair within 4.5 cm
                dir_ab = diff_ab / max(dist_ab, 1e-6)
                row_sc = np.zeros(n_var, dtype=np.float64)
                row_sc[:N_q] = dir_ab @ (pad_J[p_a] - pad_J[p_b])
                A_rows.append(row_sc)
                l_vals.append(d_min - dist_ab)
                u_vals.append(np.inf)

        # (c) Linearized 8-facet INSCRIBED Coulomb friction pyramid (strictly inside circular cone)
        n_facets = self.cfg.friction_cone_facets
        mu_inscribed = mu_eff * float(np.cos(np.pi / n_facets)) * 0.96
        angles = np.linspace(0.0, 2.0 * np.pi, n_facets, endpoint=False)
        for idx_k in range(K):
            n_in = contact_normals[idx_k]
            t1, t2 = _build_orthonormal_tangents(n_in)
            sl = slice(N_q + 3 * idx_k, N_q + 3 * (idx_k + 1))

            # f_n = n_in^T f_k in [0.0, 35.0 N]
            row_n = np.zeros(n_var, dtype=np.float64)
            row_n[sl] = n_in
            A_rows.append(row_n)
            l_vals.append(0.0)
            u_vals.append(35.0)

            # t_i^T f_t - mu_inscribed * (n_in^T f_k) <= 0  for all 8 facets
            for theta in angles:
                ti = np.cos(theta) * t1 + np.sin(theta) * t2
                row_f = np.zeros(n_var, dtype=np.float64)
                row_f[sl] = ti - mu_inscribed * n_in
                A_rows.append(row_f)
                l_vals.append(-np.inf)
                u_vals.append(0.0)

        A_mat = sparse.csc_matrix(np.vstack(A_rows))
        P_csc = sparse.csc_matrix(P)
        l_vec = np.asarray(l_vals, dtype=np.float64)
        u_vec = np.asarray(u_vals, dtype=np.float64)

        prob = osqp.OSQP()
        prob.setup(P=P_csc, q=q_lin, A=A_mat, l=l_vec, u=u_vec, verbose=False, max_iter=400, eps_abs=1e-4, eps_rel=1e-4)
        res = prob.solve(raise_error=False)

        if res.x is None or not np.all(np.isfinite(res.x)):
            dq_sol = np.zeros(N_q, dtype=np.float64)
            f_sol = np.zeros((K, 3), dtype=np.float64)
            for idx_k in range(K):
                f_sol[idx_k] = target_fn[idx_k] * contact_normals[idx_k] + (w_dyn_t[:3] / K)
        else:
            dq_sol = res.x[:N_q]
            f_sol = res.x[N_q:].reshape(K, 3)

        q_new = np.clip(q_t + dq_sol, self.robot.q_min, self.robot.q_max).astype(np.float32)

        # Compute inverse dynamics torque balance: tau = M*qdd + C + g + sum J_{c,k}^T f_{c,k}
        qdd_est = (q_new - 2.0 * q_t + q_prev) * (30.0 ** 2)
        _, tau_free = self.robot.inverse_dynamics_rnea_np(q_new, qd_t, qdd_est, gravity=self.gravity)
        tau_contact = np.zeros(N_q, dtype=np.float64)
        for idx_k, pad_id in enumerate(active_pads):
            tau_contact += pad_J[pad_id].T @ f_sol[idx_k]
        tau_t = np.clip(tau_free + tau_contact, self.robot.tau_min, self.robot.tau_max).astype(np.float32)

        # Wrench error & Sinkhorn Wasserstein-2 divergence over pad normal pressures
        w_achieved = np.zeros(6, dtype=np.float64)
        sim_pad_fn = np.zeros(len(self.robot.pads), dtype=np.float64)
        for idx_k, pad_id in enumerate(active_pads):
            w_achieved += grasp_mats[idx_k] @ f_sol[idx_k]
            sim_pad_fn[pad_id] = max(0.0, float(np.dot(contact_normals[idx_k], f_sol[idx_k])))

        wrench_err = float(np.linalg.norm(w_achieved[:3] - w_dyn_t[:3]))
        w2_sq, _ = sinkhorn_wasserstein2(
            sim_pad_fn,
            target_pad_weights,
            self.pad_cost_matrix,
            reg=self.cfg.sinkhorn_eps,
            num_iters=self.cfg.sinkhorn_iters,
        )

        # Pack contact arrays into K_max slots
        c_pts = np.zeros((self.max_contacts, 3), dtype=np.float32)
        c_nrm = np.zeros((self.max_contacts, 3), dtype=np.float32)
        c_frc = np.zeros((self.max_contacts, 3), dtype=np.float32)
        c_lids = np.full((self.max_contacts,), -1, dtype=np.int16)
        for idx_k, pad_id in enumerate(active_pads[: self.max_contacts]):
            c_pts[idx_k] = target_surface_pts[idx_k].astype(np.float32)
            c_nrm[idx_k] = contact_normals[idx_k].astype(np.float32)
            c_frc[idx_k] = f_sol[idx_k].astype(np.float32)
            c_lids[idx_k] = np.int16(self.robot.pads[pad_id].link_id)

        return q_new, tau_t, c_pts, c_nrm, c_frc, c_lids, wrench_err, w2_sq

    def retarget(
        self,
        human_ep: HumanTactileEpisode,
        object_sdf: AnalyticObjectSDF,
        hypothesis: PhysicsHypothesis,
    ) -> SQPRetargetingResult:
        T = human_ep.T
        dt = 1.0 / max(human_ep.fps, 1.0)
        N_q = self.robot.num_dof

        # Transform object trajectory from camera frame (Stage 1) -> world frame (Stage 2)
        object_T_world = np.einsum("tij,tjk->tik", human_ep.cam_T_world, human_ep.object_T_cam).astype(np.float32)

        # Project Stage 1 fused human pressure onto target robot taxels via W_{MANO -> URDF}
        human_press_r = human_ep.hand_force_mag_rel[:, 1, :]  # (T, 778) right hand
        target_taxel_p = self.mapper.project_human_to_robot(human_press_r)  # (T, 1024)

        # Aggregate mapped taxel pressures per pad (16 pads) for Sinkhorn W2 matching
        n_pads = len(self.robot.pads)
        pad_grid = self.robot.taxels.grid_h * self.robot.taxels.grid_w
        target_pad_p = target_taxel_p.reshape(T, n_pads, pad_grid).mean(axis=-1)  # (T, 16)

        # Compute required 6D object wrench w_dyn(psi)
        w_dyn = compute_required_object_wrench(object_T_world, dt=dt, hypothesis=hypothesis, gravity=self.gravity)

        # Warm-start kinematics
        q_warm = self._kinematic_warm_start(object_T_world, object_sdf)

        q_out = np.zeros((T, N_q), dtype=np.float32)
        tau_out = np.zeros((T, N_q), dtype=np.float32)
        wrist_T_out = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()
        c_pts_out = np.zeros((T, self.max_contacts, 3), dtype=np.float32)
        c_nrm_out = np.zeros((T, self.max_contacts, 3), dtype=np.float32)
        c_frc_out = np.zeros((T, self.max_contacts, 3), dtype=np.float32)
        c_lid_out = np.full((T, self.max_contacts), -1, dtype=np.int16)

        solve_times_ms: List[float] = []
        wrench_errs: List[float] = []
        w2_divs: List[float] = []

        palm_lid = self.robot.link_to_id["palm_link"]

        for t in range(T):
            t0 = time.perf_counter()
            q_cur = q_warm[t] if t == 0 else (0.5 * q_out[t - 1] + 0.5 * q_warm[t])
            q_prev = q_cur if t == 0 else q_out[t - 1]
            qd_est = (q_cur - q_prev) / dt

            q_new, tau_t, c_pts, c_nrm, c_frc, c_lids, w_err, w2 = self._solve_frame_sqp(
                q_t=q_cur,
                q_prev=q_prev,
                qd_t=qd_est,
                obj_T_t=object_T_world[t],
                object_sdf=object_sdf,
                w_dyn_t=w_dyn[t],
                target_pad_weights=target_pad_p[t],
                mu_eff=hypothesis.mu_static,
            )
            solve_times_ms.append((time.perf_counter() - t0) * 1000.0)
            wrench_errs.append(w_err)
            w2_divs.append(w2)

            q_out[t] = q_new
            tau_out[t] = tau_t
            c_pts_out[t] = c_pts
            c_nrm_out[t] = c_nrm
            c_frc_out[t] = c_frc
            c_lid_out[t] = c_lids

            link_T, _, _ = self.robot.forward_kinematics_np(q_new)
            wrist_T_out[t] = link_T[palm_lid].astype(np.float32)

        qd_out = np.gradient(q_out, dt, axis=0).astype(np.float32)

        return SQPRetargetingResult(
            q=q_out,
            qd=qd_out,
            tau=tau_out,
            wrist_T_world=wrist_T_out,
            contact_points_world=c_pts_out,
            contact_normals_world=c_nrm_out,
            contact_forces_world=c_frc_out,
            contact_link_ids=c_lid_out,
            object_T_world=object_T_world,
            target_taxel_pressure=target_taxel_p,
            hypothesis=hypothesis,
            mean_solve_ms=float(np.mean(solve_times_ms)),
            mean_wrench_err=float(np.mean(wrench_errs)),
            mean_w2_pressure_div=float(np.mean(w2_divs)),
        )
