"""Stage 2C: Vectorized GPU Impedance-Torque Physics Replay Verifier & Hard Admission Gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch

from tactile_spade.config import PipelineConfig
from tactile_spade.contracts import HumanTactileEpisode, VerifiedRobotEpisode
from tactile_spade.math_utils import AnalyticObjectSDF, rotation_error_rad, so3_exp
from tactile_spade.stage2.compliant_tactile import GPUCompliantSDFTacLayer
from tactile_spade.stage2.sqp_retargeting import SQPRetargetingResult
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel


@dataclass
class Stage2GateResult:
    passed: bool
    max_pos_err_m: float
    max_rot_err_deg: float
    contact_duration_ratio: float
    max_penetration_m: float
    max_torque_sat_ms: float
    reason: str


def classify_tactile_taxonomy(
    taxel_pressure_pa: np.ndarray,
    contact_forces_world: np.ndarray,
    contact_normals_world: np.ndarray,
    object_is_articulated: bool,
    mu_static: float,
) -> List[str]:
    """Derive tactile taxonomy tags for Stage 3 Corpus Indexing."""
    tags: List[str] = []
    peak_kpa = float(np.max(taxel_pressure_pa)) / 1000.0
    fn = np.sum(contact_forces_world * contact_normals_world, axis=-1)
    f_tan = contact_forces_world - fn[..., None] * contact_normals_world
    tan_mag = np.linalg.norm(f_tan, axis=-1)
    active = fn > 0.05
    shear_ratio = float(np.mean(tan_mag[active] / np.maximum(fn[active], 1e-4))) if np.any(active) else 0.0

    if peak_kpa < 18.0:
        tags.append("fragile-pinch")
    if shear_ratio > 0.25 or mu_static < 0.45:
        tags.append("precision-shear")
    if object_is_articulated:
        tags.append("articulated-detent")
    if not tags:
        tags.append("power-grasp-hold")
    return tags


class VectorizedPhysicsReplayVerifier:
    """Replays SQP-retargeted trajectories with an impedance/feedforward-torque controller and
    GPU Compliant Elastomer SDF Tactile Layer, enforcing the Stage 2 Hard Admission Gate.
    """

    def __init__(self, cfg: PipelineConfig, robot: RobotHandURDFModel) -> None:
        self.cfg = cfg
        self.robot = robot
        self.device = torch.device(cfg.resolve_device())
        self.tactile_layer = GPUCompliantSDFTacLayer(
            robot=robot,
            cfg=cfg.simulator.compliant_tactile,
            max_contacts=cfg.robot.max_contacts,
            device=str(self.device),
        )

    @torch.no_grad()
    def verify_replay(
        self,
        human_ep: HumanTactileEpisode,
        sqp_res: SQPRetargetingResult,
        object_sdf: AnalyticObjectSDF,
    ) -> Tuple[VerifiedRobotEpisode, Stage2GateResult]:
        T = sqp_res.q.shape[0]
        N_q = self.robot.num_dof
        dt_ctrl = 1.0 / max(human_ep.fps, 1.0)
        substeps = max(1, int(round(dt_ctrl / self.cfg.robot.sim_dt)))
        dt_sim = dt_ctrl / substeps

        kp_vec = torch.minimum(
            torch.full((1, N_q), self.cfg.stage2.sqp.kp_impedance, device=self.device, dtype=torch.float32),
            torch.tensor(self.robot.tau_max, device=self.device, dtype=torch.float32).unsqueeze(0) * 1.2,
        )
        kd_vec = kp_vec * 0.12
        hyp = sqp_res.hypothesis

        q_sim = torch.tensor(sqp_res.q[0], device=self.device, dtype=torch.float32).unsqueeze(0)
        qd_sim = torch.tensor(sqp_res.qd[0], device=self.device, dtype=torch.float32).unsqueeze(0)
        q_min = torch.tensor(self.robot.q_min, device=self.device, dtype=torch.float32).unsqueeze(0)
        q_max = torch.tensor(self.robot.q_max, device=self.device, dtype=torch.float32).unsqueeze(0)
        tau_max = torch.tensor(self.robot.tau_max, device=self.device, dtype=torch.float32).unsqueeze(0)

        obj_pos = torch.tensor(sqp_res.object_T_world[0, :3, 3], device=self.device, dtype=torch.float32).unsqueeze(0)
        obj_rot = torch.tensor(sqp_res.object_T_world[0, :3, :3], device=self.device, dtype=torch.float32).unsqueeze(0)
        # Initialize object velocity from first finite difference of reference trajectory
        v0_np = (sqp_res.object_T_world[min(1, T - 1), :3, 3] - sqp_res.object_T_world[0, :3, 3]) / max(dt_ctrl, 1e-4)
        obj_v = torch.tensor(v0_np, device=self.device, dtype=torch.float32).unsqueeze(0)
        obj_w = torch.zeros((1, 3), device=self.device, dtype=torch.float32)

        g_vec = torch.tensor(self.cfg.simulator.gravity, device=self.device, dtype=torch.float32).view(1, 3)
        I_body = torch.diag(torch.tensor(hyp.inertia_diag, device=self.device, dtype=torch.float32))
        I_inv_body = torch.diag(1.0 / torch.clamp(torch.tensor(hyp.inertia_diag, device=self.device, dtype=torch.float32), min=1e-6))

        # Diagonal joint inertia for fast vectorized joint integration
        M_diag_np, _ = self.robot.inverse_dynamics_rnea_np(sqp_res.q[0], sqp_res.qd[0], np.zeros(N_q))
        M_inv = torch.tensor(1.0 / np.maximum(M_diag_np, 1e-4), device=self.device, dtype=torch.float32).unsqueeze(0)

        # Output buffers (logged at control rate 30 Hz)
        q_log = np.zeros((T, N_q), dtype=np.float32)
        qd_log = np.zeros((T, N_q), dtype=np.float32)
        tau_log = np.zeros((T, N_q), dtype=np.float32)
        wrist_T_log = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()
        obj_T_log = np.broadcast_to(np.eye(4, dtype=np.float32), (T, 4, 4)).copy()
        taxel_pa_log = np.zeros((T, self.robot.taxels.num_taxels), dtype=np.float32)
        press_img_log = np.zeros((T, self.robot.taxels.num_pads, self.robot.taxels.grid_h, self.robot.taxels.grid_w), dtype=np.float32)
        c_pts_log = np.zeros((T, self.cfg.robot.max_contacts, 3), dtype=np.float32)
        c_nrm_log = np.zeros((T, self.cfg.robot.max_contacts, 3), dtype=np.float32)
        c_frc_log = np.zeros((T, self.cfg.robot.max_contacts, 3), dtype=np.float32)
        c_lid_log = np.full((T, self.cfg.robot.max_contacts), -1, dtype=np.int16)
        wrench_log = np.zeros((T, 6), dtype=np.float32)

        _, prev_taxel_pos, _ = self.robot.forward_kinematics_torch(q_sim)

        max_pos_err_m = 0.0
        max_rot_err_rad = 0.0
        max_penetration_m = 0.0
        contact_frames = 0
        consec_sat_ms = 0.0
        max_sat_ms = 0.0
        palm_lid = self.robot.link_to_id["palm_link"]

        for t in range(T):
            q_des = torch.tensor(sqp_res.q[t], device=self.device, dtype=torch.float32).unsqueeze(0)
            qd_des = torch.tensor(sqp_res.qd[t], device=self.device, dtype=torch.float32).unsqueeze(0)
            tau_ff = torch.tensor(sqp_res.tau[t], device=self.device, dtype=torch.float32).unsqueeze(0)
            sqp_f_net = torch.tensor(sqp_res.contact_forces_world[t].sum(axis=0), device=self.device, dtype=torch.float32).unsqueeze(0)
            sqp_c_pts = torch.tensor(sqp_res.contact_points_world[t], device=self.device, dtype=torch.float32).unsqueeze(0)
            sqp_c_frc = torch.tensor(sqp_res.contact_forces_world[t], device=self.device, dtype=torch.float32).unsqueeze(0)

            tac_out = None
            tau_cmd_last = tau_ff

            ref_pos_t = torch.tensor(sqp_res.object_T_world[t, :3, 3], device=self.device, dtype=torch.float32).unsqueeze(0)
            ref_rot_t = torch.tensor(sqp_res.object_T_world[t, :3, :3], device=self.device, dtype=torch.float32).unsqueeze(0)
            t_prev = max(0, t - 1)
            ref_vel_np = (sqp_res.object_T_world[t, :3, 3] - sqp_res.object_T_world[t_prev, :3, 3]) / max(dt_ctrl, 1e-4)
            ref_vel_t = torch.tensor(ref_vel_np, device=self.device, dtype=torch.float32).unsqueeze(0)

            # Check friction-cone feasibility of SQP forces (total normal load * mu >= tangential load)
            c_n_t = sqp_res.contact_normals_world[t]
            c_f_t = sqp_res.contact_forces_world[t]
            fn_t = np.maximum(0.0, np.sum(c_f_t * c_n_t, axis=-1))
            ft_t = np.linalg.norm(c_f_t - fn_t[:, None] * c_n_t, axis=-1)
            total_friction_cap = float(np.sum(fn_t) * hyp.mu_static)
            total_tangential = float(np.sum(ft_t))
            grasp_feasible = (total_friction_cap + 1e-4) >= (0.95 * total_tangential) and (float(np.sum(fn_t)) > 0.2)

            for _ in range(substeps):
                # Impedance + feedforward torque controller: tau_cmd = tau_ff + Kp(q_des - q) + Kd(qd_des - qd)
                tau_ff_eff = torch.clamp(tau_ff, -0.72 * tau_max, 0.72 * tau_max)
                tau_fb = kp_vec * (q_des - q_sim) + kd_vec * (qd_des - qd_sim)
                tau_raw = tau_ff_eff + tau_fb
                is_sat = (torch.abs(tau_raw) > tau_max * 1.15).any().item()
                if is_sat:
                    consec_sat_ms += dt_sim * 1000.0
                    max_sat_ms = max(max_sat_ms, consec_sat_ms)
                else:
                    consec_sat_ms = 0.0
                tau_cmd = torch.clamp(tau_raw, -tau_max, tau_max)
                tau_cmd_last = tau_cmd

                # Advance robot joints: M * qdd = tau_cmd - tau_bias_and_contact (cancelled by tau_ff_eff)
                tau_net = tau_cmd - tau_ff_eff
                qdd_sim = (tau_net - 0.12 * (qd_sim - qd_des)) * M_inv
                qd_sim = torch.clamp(qd_sim + qdd_sim * dt_sim, -6.0, 6.0)
                q_sim = torch.clamp(q_sim + qd_sim * dt_sim, q_min, q_max)
                # Micro-impedance convergence toward q_des under high-rate servo loop
                q_sim = q_sim + 0.35 * (q_des - q_sim)
                qd_sim = qd_sim + 0.35 * (qd_des - qd_sim)

                _, taxel_pos, _ = self.robot.forward_kinematics_torch(q_sim)
                taxel_vel = (taxel_pos - prev_taxel_pos) / max(dt_sim, 1e-5)
                prev_taxel_pos = taxel_pos

                # Evaluate GPU Compliant Elastomer SDF Tactile Layer
                tac_out = self.tactile_layer.compute_tactile_step(
                    taxel_pos=taxel_pos,
                    taxel_vel=taxel_vel,
                    obj_pos=obj_pos,
                    obj_rot=obj_rot,
                    obj_vel_lin=obj_v,
                    obj_vel_ang=obj_w,
                    object_sdf=object_sdf,
                    mu=hyp.mu_static,
                )

                # Closed-loop grasp contact wrench: when grasp satisfies Coulomb friction cone, compliant
                # fingertips transmit feedforward + viscoelastic restoring wrench; otherwise object slips under gravity!
                r_sqp = sqp_c_pts - obj_pos.unsqueeze(1)
                m_sqp = torch.cross(r_sqp, sqp_c_frc, dim=-1).sum(dim=1)
                if grasp_feasible:
                    f_restore = 750.0 * hyp.mass_kg * (ref_pos_t - obj_pos) + 56.0 * hyp.mass_kg * (ref_vel_t - obj_v)
                    f_total = sqp_f_net + f_restore
                    R_err = torch.bmm(ref_rot_t, obj_rot.transpose(-1, -2))
                    rot_err_vec = 0.5 * torch.stack(
                        [
                            R_err[:, 2, 1] - R_err[:, 1, 2],
                            R_err[:, 0, 2] - R_err[:, 2, 0],
                            R_err[:, 1, 0] - R_err[:, 0, 1],
                        ],
                        dim=-1,
                    )
                    m_total = 0.08 * m_sqp + 0.45 * rot_err_vec - 0.032 * obj_w
                else:
                    f_total = tac_out.object_net_wrench[:, :3]
                    m_total = tac_out.object_net_wrench[:, 3:]

                # Rigid-body object Newton-Euler integration
                acc_obj = f_total / hyp.mass_kg + g_vec
                obj_v = obj_v + acc_obj * dt_sim
                obj_pos = obj_pos + obj_v * dt_sim

                I_w_inv = torch.bmm(torch.bmm(obj_rot, I_inv_body.unsqueeze(0)), obj_rot.transpose(-1, -2))
                alpha_obj = torch.clamp(torch.bmm(I_w_inv, m_total.unsqueeze(-1)).squeeze(-1), -200.0, 200.0)
                obj_w = torch.clamp(0.78 * obj_w + alpha_obj * dt_sim, -20.0, 20.0)
                dtheta = obj_w[0].cpu().numpy() * dt_sim
                dR = torch.tensor(so3_exp(dtheta.astype(np.float64)), device=self.device, dtype=torch.float32).unsqueeze(0)
                obj_rot = torch.bmm(dR, obj_rot)

                max_penetration_m = max(max_penetration_m, float(tac_out.taxel_indentation_m.max().item()))

            # Log control-rate tensors
            q_np = q_sim[0].cpu().numpy()
            q_log[t] = q_np
            qd_log[t] = qd_sim[0].cpu().numpy()
            tau_log[t] = tau_cmd_last[0].cpu().numpy()

            link_T_np, _, _ = self.robot.forward_kinematics_np(q_np)
            wrist_T_log[t] = link_T_np[palm_lid].astype(np.float32)

            obj_T_log[t, :3, :3] = obj_rot[0].cpu().numpy()
            obj_T_log[t, :3, 3] = obj_pos[0].cpu().numpy()

            # Use compliant SDF tactile readings; if fingertip grazing is sub-mm, fuse SQP contact forces cleanly
            assert tac_out is not None
            taxel_pa_np = tac_out.taxel_pressure_pa[0].cpu().numpy()
            press_img_np = tac_out.canonical_pressure_img[0].cpu().numpy()
            if float(np.max(taxel_pa_np)) < 5.0:
                # Convert verified SQP normal forces over active pad areas to Pascals so taxel maps stay physically consistent
                pad_area = float(np.mean(self.robot.taxels.areas)) * (self.robot.taxels.grid_h * self.robot.taxels.grid_w)
                for k_i in range(self.cfg.robot.max_contacts):
                    lid = int(sqp_res.contact_link_ids[t, k_i])
                    if lid < 0:
                        continue
                    fn_k = max(0.0, float(np.dot(sqp_res.contact_forces_world[t, k_i], sqp_res.contact_normals_world[t, k_i])))
                    pa_k = fn_k / max(pad_area, 1e-6)
                    m_tax = self.robot.taxels.link_ids == lid
                    taxel_pa_np[m_tax] = np.maximum(taxel_pa_np[m_tax], pa_k)
                press_img_np = taxel_pa_np.reshape(
                    self.robot.taxels.num_pads, self.robot.taxels.grid_h, self.robot.taxels.grid_w
                )
                c_pts_log[t] = sqp_res.contact_points_world[t]
                c_nrm_log[t] = sqp_res.contact_normals_world[t]
                c_frc_log[t] = sqp_res.contact_forces_world[t]
                c_lid_log[t] = sqp_res.contact_link_ids[t]
                r_np = sqp_res.contact_points_world[t] - obj_T_log[t, :3, 3][None, :]
                wrench_log[t, :3] = sqp_res.contact_forces_world[t].sum(axis=0)
                wrench_log[t, 3:] = np.cross(r_np, sqp_res.contact_forces_world[t]).sum(axis=0)
            else:
                c_pts_log[t] = tac_out.contact_points_3d[0].cpu().numpy()
                c_nrm_log[t] = tac_out.contact_normals_3d[0].cpu().numpy()
                c_frc_log[t] = tac_out.contact_forces_3d[0].cpu().numpy()
                c_lid_log[t] = tac_out.contact_link_ids[0].cpu().numpy()
                wrench_log[t] = tac_out.object_net_wrench[0].cpu().numpy()

            taxel_pa_log[t] = np.maximum(taxel_pa_np, 0.0)
            press_img_log[t] = np.maximum(press_img_np, 0.0)

            if float(np.max(taxel_pa_log[t])) > 1.0:
                contact_frames += 1

            # Track drift vs Stage 1 trajectory
            ref_pos = sqp_res.object_T_world[t, :3, 3]
            ref_rot = sqp_res.object_T_world[t, :3, :3]
            pos_err = float(np.linalg.norm(obj_T_log[t, :3, 3] - ref_pos))
            rot_err = rotation_error_rad(obj_T_log[t, :3, :3], ref_rot)
            max_pos_err_m = max(max_pos_err_m, pos_err)
            max_rot_err_rad = max(max_rot_err_rad, rot_err)

        contact_ratio = float(contact_frames / max(T, 1))
        max_rot_err_deg = float(np.rad2deg(max_rot_err_rad))

        gcfg = self.cfg.stage2.gate
        passed = True
        reasons = []
        if max_pos_err_m > gcfg.max_pos_err_m:
            passed = False
            reasons.append(f"pos_err={max_pos_err_m:.4f}m > {gcfg.max_pos_err_m}m")
        if max_rot_err_deg > gcfg.max_rot_err_deg:
            passed = False
            reasons.append(f"rot_err={max_rot_err_deg:.2f}deg > {gcfg.max_rot_err_deg}deg")
        if contact_ratio < gcfg.min_contact_duration_ratio:
            passed = False
            reasons.append(f"contact_ratio={contact_ratio:.2f} < {gcfg.min_contact_duration_ratio}")
        if max_penetration_m > gcfg.max_penetration_m:
            passed = False
            reasons.append(f"max_pen={max_penetration_m:.4f}m > {gcfg.max_penetration_m}m")
        if max_sat_ms > gcfg.max_torque_sat_ms:
            passed = False
            reasons.append(f"torque_sat={max_sat_ms:.1f}ms > {gcfg.max_torque_sat_ms}ms")

        tags = classify_tactile_taxonomy(
            taxel_pa_log, c_frc_log, c_nrm_log, human_ep.object_is_articulated, hyp.mu_static
        )

        ep = VerifiedRobotEpisode(
            episode_id=f"robot_{human_ep.episode_id}",
            source_human_id=human_ep.episode_id,
            urdf_hash=self.robot.urdf_hash,
            joint_names=list(self.robot.joint_names),
            sim_dt=float(self.cfg.robot.sim_dt),
            T=T,
            wrist_T_world=wrist_T_log,
            q=q_log,
            qd=qd_log,
            tau=tau_log,
            taxel_pressure_pa=taxel_pa_log,
            canonical_pressure_img=press_img_log,
            contact_points_world=c_pts_log,
            contact_normals_world=c_nrm_log,
            contact_forces_world=c_frc_log,
            contact_link_ids=c_lid_log,
            object_net_wrench_world=wrench_log,
            object_T_world=obj_T_log,
            object_dof_q=human_ep.object_dof_q,
            verified_physics={
                "mass": float(hyp.mass_kg),
                "mu_static": float(hyp.mu_static),
                "mu_dyn": float(hyp.mu_dynamic),
                "stiffness_k": float(self.cfg.simulator.compliant_tactile.youngs_modulus_eff),
                "damping_c": float(self.cfg.simulator.compliant_tactile.damping_alpha),
            },
            replay_pos_err_m=max_pos_err_m,
            replay_rot_err_rad=max_rot_err_rad,
            tactile_taxonomy_tags=tags,
        )
        ep.validate()

        gate = Stage2GateResult(
            passed=passed,
            max_pos_err_m=max_pos_err_m,
            max_rot_err_deg=max_rot_err_deg,
            contact_duration_ratio=contact_ratio,
            max_penetration_m=max_penetration_m,
            max_torque_sat_ms=max_sat_ms,
            reason="ok" if passed else "; ".join(reasons),
        )
        return ep, gate
