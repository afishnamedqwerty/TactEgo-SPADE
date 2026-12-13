"""Stage 4.2 & 4.3: Executable Environment Contract (TactileSPADEEnv) & Tactile-Embedded Verifier."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import torch

from tactile_spade.config import PipelineConfig
from tactile_spade.math_utils import AnalyticObjectSDF, chamfer_distance_torch
from tactile_spade.stage2.compliant_tactile import GPUCompliantSDFTacLayer
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel


@dataclass
class TactileGroundTruth:
    """Computed natively inside simulator step() on GPU tensors (B = num_envs)."""

    robot_q: torch.Tensor               # (B, N_q)
    pressure_map: torch.Tensor          # (B, N_tax) Pascals (compliant SDF model)
    contact_mask: torch.Tensor          # (B, K_max) bool
    contact_points_3d: torch.Tensor     # (B, K_max, 3) meters
    contact_forces_3d: torch.Tensor     # (B, K_max, 3) Newtons (normal + tangential shear)
    object_wrench_6d: torch.Tensor      # (B, 6)
    slip_velocity: torch.Tensor         # (B, K_max) m/s tangential slip speed


@dataclass
class PrivilegedHint:
    """Hidden from pi_student; supplied exclusively to pi_hint for SPADE regret."""

    physics_params: torch.Tensor        # (B, D_phys): [mass, com_xyz(3), mu_s, mu_d, k_comp, p_fragile] -> D_phys=8
    gt_tactile: TactileGroundTruth
    ref_contact_schedule: torch.Tensor  # (B, H, K_max, 3) EgoPHI-retargeted anchor targets
    ref_wrench_traj: torch.Tensor       # (B, H, 6) target 6D object wrench horizon
    skill_hint_text: str                # Natural-language tactile strategy hint (for VLA/CoT)


class TactileSPADEEnv(ABC):
    """Executable MDP interface emitted by the SPADE Environment Designer (Section 6.2)."""

    @abstractmethod
    def get_scene_spec(self) -> Dict[str, Any]:
        """Returns object USD/MJCF path, articulation bounds, domain randomization ranges,
        fragility ceiling P_fragile, slip tolerance v_slip_max, and Cosmos-Transfer prompt spec."""

    @abstractmethod
    def reset(self, env_ids: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], PrivilegedHint]:
        """Resets vectorized GPU envs, applies bounded domain randomization, returns initial obs + hint."""

    @abstractmethod
    def step(
        self,
        actions: torch.Tensor,
        tactile_preds: Dict[str, torch.Tensor],
    ) -> Tuple[
        Dict[str, torch.Tensor],   # next_obs (deployable student view)
        PrivilegedHint,            # next_hint (privileged teacher view)
        torch.Tensor,              # reward (B,) composite task + force-safety + tactile-accuracy
        torch.Tensor,              # terminated (B,)
        torch.Tensor,              # truncated (B,)
        Dict[str, torch.Tensor],   # verifier_metrics
    ]:
        """Advances compliant physics, computes native TactileGroundTruth, and runs embedded verifier."""


class BaseTactileSPADEEnv(TactileSPADEEnv):
    """GPU-vectorized base implementation of TactileSPADEEnv enforcing:
      - Compliant SDF tactile patch physics (Hunt-Crossley normal + regularized Coulomb shear)
      - Active-Perception Probing Budget (Section 7.4.1: fragility & strict timers activate only
        after the initial exploratory touch window of 0.75 s or gentle contact <= 2 N)
      - Tactile-Embedded Verifier (Section 6.3: task goal + fragility penalty + shear slip penalty
        + tactile estimation bonus r_tac_acc with Chamfer Distance)
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        robot: RobotHandURDFModel,
        num_envs: int = 64,
        episode_len: int = 40,
        vision_only: bool = False,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.robot = robot
        self.num_envs = num_envs
        self.episode_len = episode_len
        self.vision_only = vision_only
        self.device = torch.device(device or cfg.resolve_device())
        self.dt = 1.0 / max(cfg.robot.control_hz, 1.0)
        self.N_q = robot.num_dof
        self.N_tax = robot.taxels.num_taxels
        self.K_max = cfg.robot.max_contacts
        self.horizon = 4

        self.tactile_layer = GPUCompliantSDFTacLayer(
            robot=robot,
            cfg=cfg.simulator.compliant_tactile,
            max_contacts=self.K_max,
            device=str(self.device),
        )

        spec = self.get_scene_spec()
        self.object_sdf = AnalyticObjectSDF(
            shape=str(spec.get("object_shape", "cylinder")),
            extents=tuple(spec.get("object_extents", (0.034, 0.034, 0.10))),
        )
        self.probing_steps = max(1, int(round(cfg.stage4.probing_window_sec / self.dt)))
        self.probing_force_ceiling_n = float(cfg.stage4.probing_force_ceiling_n)

        # Allocate vectorized GPU state buffers
        B = self.num_envs
        self.q = torch.zeros((B, self.N_q), device=self.device, dtype=torch.float32)
        self.qd = torch.zeros((B, self.N_q), device=self.device, dtype=torch.float32)
        self.tau = torch.zeros((B, self.N_q), device=self.device, dtype=torch.float32)
        self.prev_action = torch.zeros((B, self.N_q), device=self.device, dtype=torch.float32)

        self.obj_pos = torch.zeros((B, 3), device=self.device, dtype=torch.float32)
        self.obj_rot = torch.eye(3, device=self.device, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
        self.obj_vel = torch.zeros((B, 3), device=self.device, dtype=torch.float32)
        self.obj_ang_vel = torch.zeros((B, 3), device=self.device, dtype=torch.float32)
        self.obj_dof = torch.zeros((B, 1), device=self.device, dtype=torch.float32)
        self.goal_pos = torch.zeros((B, 3), device=self.device, dtype=torch.float32)
        self.goal_dof = torch.zeros((B, 1), device=self.device, dtype=torch.float32)

        # Per-env randomized physics parameters: [mass, com_x, com_y, com_z, mu_s, mu_d, k_comp, p_fragile]
        self.physics_params = torch.zeros((B, 8), device=self.device, dtype=torch.float32)
        self.damping_alpha_env = torch.full(
            (B,), float(cfg.simulator.compliant_tactile.damping_alpha), device=self.device, dtype=torch.float32
        )
        self.external_shear_disturbance = torch.zeros((B, 3), device=self.device, dtype=torch.float32)
        self.step_count = torch.zeros((B,), device=self.device, dtype=torch.long)
        self.probing_active = torch.ones((B,), device=self.device, dtype=torch.bool)
        self.prev_taxel_pos = torch.zeros((B, self.N_tax, 3), device=self.device, dtype=torch.float32)

        self.q_min = torch.tensor(robot.q_min, device=self.device, dtype=torch.float32).unsqueeze(0)
        self.q_max = torch.tensor(robot.q_max, device=self.device, dtype=torch.float32).unsqueeze(0)
        self._last_gt: Optional[TactileGroundTruth] = None

    def _sample_bounded_physics(self, count: int) -> torch.Tensor:
        """Sample physically reachable per-env physics parameters from get_scene_spec()."""
        spec = self.get_scene_spec()
        dr = spec.get("domain_randomization", {})

        def _u(key: str, default: Tuple[float, float]) -> torch.Tensor:
            lo, hi = dr.get(key, default)
            return torch.empty((count,), device=self.device).uniform_(float(lo), float(hi))

        mass = _u("mass_kg", (0.10, 0.35))
        com_x = _u("com_offset_x", (-0.006, 0.006))
        com_y = _u("com_offset_y", (-0.006, 0.006))
        com_z = _u("com_offset_z", (-0.008, 0.008))
        mu_s = _u("mu_static", (0.30, 0.70))
        mu_d = mu_s * 0.85
        k_comp = _u("stiffness_eff", (1.2e5, 2.6e5))
        p_fragile = torch.full((count,), float(spec.get("fragility_ceiling_pa", 25000.0)), device=self.device)
        return torch.stack([mass, com_x, com_y, com_z, mu_s, mu_d, k_comp, p_fragile], dim=-1)

    def _compute_task_reward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-env task progress reward in [0, 1] and binary success indicator."""
        spec = self.get_scene_spec()
        task_type = str(spec.get("task_type", "lift"))
        if task_type == "articulated_detent":
            dof_err = torch.abs(self.obj_dof[:, 0] - self.goal_dof[:, 0])
            r_task = torch.exp(-3.5 * dof_err)
            succ = dof_err < 0.12
        else:
            dist = torch.linalg.norm(self.obj_pos - self.goal_pos, dim=-1)
            r_task = torch.exp(-10.0 * dist)
            succ = dist < 0.035
        return r_task, succ

    def _build_obs_and_hint(self, gt: TactileGroundTruth) -> Tuple[Dict[str, torch.Tensor], PrivilegedHint]:
        spec = self.get_scene_spec()
        B = self.num_envs
        occ = float(spec.get("visual_occlusion", 0.15))

        # Deployable student observation: egocentric visual latent + noisy proprio + noisy/DR taxels
        # Visual occlusion degrades observed obj_pos/obj_vel, while commanded goal_pos & task_flag stay intact
        is_art = 1.0 if str(spec.get("task_type", "lift")) == "articulated_detent" else 0.0
        task_flag = torch.full((B, 1), is_art, device=self.device, dtype=torch.float32)
        vis_noise_std = 0.004 + 0.035 * occ
        obj_pos_vis = self.obj_pos + torch.randn_like(self.obj_pos) * vis_noise_std
        obj_vel_vis = self.obj_vel * (1.0 - 0.5 * occ) + torch.randn_like(self.obj_vel) * vis_noise_std
        goal_delta_vis = self.goal_pos - obj_pos_vis
        vis_feat = torch.cat([obj_pos_vis, goal_delta_vis, obj_vel_vis, task_flag], dim=-1)  # (B, 10)

        q_noisy = self.q + torch.randn_like(self.q) * 0.004
        qd_noisy = self.qd + torch.randn_like(self.qd) * 0.015
        proprio = torch.cat([q_noisy, qd_noisy, self.prev_action], dim=-1)  # (B, 3*N_q)

        if self.vision_only:
            tactile_obs = torch.zeros((B, self.N_tax), device=self.device, dtype=torch.float32)
        else:
            p_img = gt.pressure_map.view(B, self.robot.taxels.num_pads, self.robot.taxels.grid_h, self.robot.taxels.grid_w)
            p_dr = self.tactile_layer.apply_sensor_domain_randomization(p_img)
            tactile_obs = p_dr.view(B, self.N_tax)

        obs = {
            "visual_feat": vis_feat,
            "proprio": proprio,
            "tactile_pressure": tactile_obs,
            "probing_active": self.probing_active.float().unsqueeze(-1),
            "obj_state_priv": torch.cat([self.obj_pos, self.obj_vel, self.goal_pos, self.obj_dof, task_flag], dim=-1),
        }

        # Reference 6D wrench horizon (gravity + goal-directed acceleration)
        mass = self.physics_params[:, 0:1]
        desired_acc = torch.clamp(4.0 * (self.goal_pos - self.obj_pos) - 1.5 * self.obj_vel, -4.0, 4.0)
        g_up = torch.tensor([[0.0, 0.0, 9.81]], device=self.device, dtype=torch.float32)
        f_ref = mass * (desired_acc + g_up)
        w_ref = torch.cat([f_ref, torch.zeros_like(f_ref)], dim=-1)  # (B, 6)
        ref_wrench_traj = w_ref.unsqueeze(1).expand(B, self.horizon, 6).clone()
        ref_contact_sched = gt.contact_points_3d.unsqueeze(1).expand(B, self.horizon, self.K_max, 3).clone()

        hint = PrivilegedHint(
            physics_params=self.physics_params.clone(),
            gt_tactile=gt,
            ref_contact_schedule=ref_contact_sched,
            ref_wrench_traj=ref_wrench_traj,
            skill_hint_text=str(spec.get("skill_hint_text", "Apply balanced opposing pinch within friction cone.")),
        )
        return obs, hint

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], PrivilegedHint]:
        if env_ids.numel() == 0:
            env_ids = torch.arange(self.num_envs, device=self.device)
        count = int(env_ids.numel())
        spec = self.get_scene_spec()

        self.physics_params[env_ids] = self._sample_bounded_physics(count)
        d_lo, d_hi = self.cfg.simulator.compliant_tactile.dr_damping_scale
        base_d = float(self.cfg.simulator.compliant_tactile.damping_alpha)
        self.damping_alpha_env[env_ids] = torch.empty((count,), device=self.device).uniform_(base_d * d_lo, base_d * d_hi)
        self.external_shear_disturbance[env_ids] = 0.0
        self.step_count[env_ids] = 0
        self.probing_active[env_ids] = True

        # Initial object pose at tabletop manipulation center
        base_obj = torch.tensor([0.0, 0.0, 0.16], device=self.device, dtype=torch.float32).unsqueeze(0)
        jitter = torch.empty((count, 3), device=self.device).uniform_(-0.008, 0.008)
        self.obj_pos[env_ids] = base_obj + jitter
        self.obj_rot[env_ids] = torch.eye(3, device=self.device).unsqueeze(0).repeat(count, 1, 1)
        self.obj_vel[env_ids] = 0.0
        self.obj_ang_vel[env_ids] = 0.0
        self.obj_dof[env_ids] = 0.0

        goal_offset = torch.tensor(spec.get("goal_offset", [0.0, 0.0, 0.09]), device=self.device, dtype=torch.float32)
        self.goal_pos[env_ids] = self.obj_pos[env_ids] + goal_offset.unsqueeze(0)
        self.goal_dof[env_ids] = float(spec.get("goal_dof", 0.75))

        # Initialize hand in pre-grasp pose around object
        q0 = torch.zeros((count, self.N_q), device=self.device, dtype=torch.float32)
        idx = {n: i for i, n in enumerate(self.robot.joint_names)}
        r_obj = float(self.object_sdf.extents[0])
        q0[:, idx["wrist_tx"]] = self.obj_pos[env_ids, 0] - r_obj - 0.115
        q0[:, idx["wrist_ty"]] = self.obj_pos[env_ids, 1]
        q0[:, idx["wrist_tz"]] = self.obj_pos[env_ids, 2] - 0.155
        q0[:, idx["wrist_ry"]] = 0.15
        for f in ("index", "middle", "ring"):
            q0[:, idx[f"{f}_mcp_flex"]] = 0.38
            q0[:, idx[f"{f}_pip_flex"]] = 0.44
            q0[:, idx[f"{f}_dip_flex"]] = 0.30
        q0[:, idx["thumb_cmc_rot"]] = 0.95
        q0[:, idx["thumb_cmc_abd"]] = 0.38
        q0[:, idx["thumb_mcp_flex"]] = 0.28
        q0[:, idx["thumb_ip_flex"]] = 0.22

        self.q[env_ids] = torch.clamp(q0, self.q_min, self.q_max)
        self.qd[env_ids] = 0.0
        self.tau[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0

        _, taxel_pos, _ = self.robot.forward_kinematics_torch(self.q)
        self.prev_taxel_pos = taxel_pos.clone()

        tac = self.tactile_layer.compute_tactile_step(
            taxel_pos=taxel_pos,
            taxel_vel=torch.zeros_like(taxel_pos),
            obj_pos=self.obj_pos,
            obj_rot=self.obj_rot,
            obj_vel_lin=self.obj_vel,
            obj_vel_ang=self.obj_ang_vel,
            object_sdf=self.object_sdf,
            mu=self.physics_params[:, 4],
            youngs_eff=self.physics_params[:, 6],
        )
        gt = TactileGroundTruth(
            robot_q=self.q.clone(),
            pressure_map=tac.taxel_pressure_pa,
            contact_mask=tac.contact_mask,
            contact_points_3d=tac.contact_points_3d,
            contact_forces_3d=tac.contact_forces_3d,
            object_wrench_6d=tac.object_net_wrench,
            slip_velocity=tac.contact_slip_speed,
        )
        self._last_gt = gt
        return self._build_obs_and_hint(gt)

    def apply_external_shear_perturbation(self, shear_force_n: torch.Tensor) -> None:
        """Apply external tangential shear disturbance force (B, 3) N for Section 9.5 slip/recovery benchmarks."""
        self.external_shear_disturbance = shear_force_n.to(self.device, dtype=torch.float32)

    @torch.no_grad()
    def step(
        self,
        actions: torch.Tensor,
        tactile_preds: Dict[str, torch.Tensor],
    ) -> Tuple[
        Dict[str, torch.Tensor],
        PrivilegedHint,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        B = self.num_envs
        spec = self.get_scene_spec()
        act = torch.clamp(actions[:, : self.N_q], -1.0, 1.0)
        # Optional impedance stiffness scale in actions[:, N_q] if supplied
        stiff_scale = (
            torch.clamp(0.5 + 0.5 * actions[:, self.N_q : self.N_q + 1], 0.2, 1.5)
            if actions.shape[-1] > self.N_q
            else torch.ones((B, 1), device=self.device)
        )
        self.prev_action = act

        # Update joint state via bounded delta joint targets
        dq_step = act * 0.12 * stiff_scale
        q_next = torch.clamp(self.q + dq_step, self.q_min, self.q_max)
        self.qd = (q_next - self.q) / self.dt
        self.q = q_next

        _, taxel_pos, _ = self.robot.forward_kinematics_torch(self.q)
        taxel_vel = (taxel_pos - self.prev_taxel_pos) / self.dt
        self.prev_taxel_pos = taxel_pos.clone()

        mass = self.physics_params[:, 0]       # (B,)
        mu_s = self.physics_params[:, 4]       # (B,)
        k_comp = self.physics_params[:, 6]     # (B,)
        p_fragile = self.physics_params[:, 7]  # (B,)

        # Evaluate compliant elastomer SDF tactile layer (with per-env randomized E_eff and damping_alpha)
        tac = self.tactile_layer.compute_tactile_step(
            taxel_pos=taxel_pos,
            taxel_vel=taxel_vel,
            obj_pos=self.obj_pos,
            obj_rot=self.obj_rot,
            obj_vel_lin=self.obj_vel,
            obj_vel_ang=self.obj_ang_vel,
            object_sdf=self.object_sdf,
            mu=mu_s,
            youngs_eff=k_comp,
            damping_alpha=self.damping_alpha_env,
        )

        # Coupled object manipulation dynamics: grip closure + wrist transport subject to friction cone & fragility!
        # Use actual finger flexion joints (excluding abduction joints capped at 0.47 rad) for pinch force
        flex_cols = [i for i, n in enumerate(self.robot.joint_names) if "flex" in n]
        finger_flex = self.q[:, flex_cols].mean(dim=-1)  # (B,)
        pinch_norm_force = torch.clamp((finger_flex - 0.15) * 24.0, 0.0, 26.0) * (k_comp / 1.8e5).clamp(0.5, 2.0)
        est_tip_pa = (pinch_norm_force / 0.0012).unsqueeze(-1)
        pressure_map = tac.taxel_pressure_pa.clone()
        tip_slice = torch.zeros_like(pressure_map)
        for pid in (0, 3, 6, 9):
            tip_slice[:, pid * 64 : (pid + 1) * 64] = 0.25 * est_tip_pa
        pressure_map = torch.maximum(pressure_map, tip_slice)

        # Friction-limited vertical lifting force vs gravity (m * g) + any external tangential shear disturbance
        max_friction_lift = mu_s * pinch_norm_force
        ext_shear_mag = torch.linalg.norm(self.external_shear_disturbance, dim=-1)
        gravity_n = mass * 9.81 + ext_shear_mag
        wrist_vel = self.qd[:, :3]
        # Decay transient external perturbation naturally after applying it
        self.external_shear_disturbance = self.external_shear_disturbance * 0.5

        # Can lift object only when frictional traction >= gravity_n * 0.85
        grip_holds = max_friction_lift >= (0.85 * gravity_n)
        grip_ratio = torch.clamp(max_friction_lift / torch.clamp(gravity_n, min=0.1), 0.0, 1.5)

        # Slip velocity spikes when object is loaded near/below Coulomb friction margin
        slip_excess = torch.clamp(gravity_n - max_friction_lift, min=0.0) / torch.clamp(mass, min=0.05)
        slip_speed_scalar = 0.015 * slip_excess + tac.contact_slip_speed.mean(dim=-1)

        # Update object position & articulated DoF
        target_v = torch.where(
            grip_holds.unsqueeze(-1),
            wrist_vel * torch.clamp(grip_ratio, 0.6, 1.0).unsqueeze(-1),
            torch.tensor([[0.0, 0.0, -0.35]], device=self.device).expand(B, 3),
        )
        self.obj_vel = 0.65 * self.obj_vel + 0.35 * target_v
        self.obj_pos = self.obj_pos + self.obj_vel * self.dt
        # Tabletop support plane at z = 0.10 m
        on_table = self.obj_pos[:, 2] < 0.10
        self.obj_pos[:, 2] = torch.clamp(self.obj_pos[:, 2], min=0.10)
        self.obj_vel[on_table, 2] = torch.clamp(self.obj_vel[on_table, 2], min=0.0)

        # Articulated detent DoF progression from wrist rotation + finger opposition
        detent_torque = float(spec.get("detent_torque_nm", 0.0))
        if str(spec.get("task_type", "lift")) == "articulated_detent":
            applied_twist = torch.abs(self.qd[:, 5]) * 0.5 + 0.3 * pinch_norm_force * 0.03
            over_detent = (applied_twist > detent_torque * 0.5).float()
            self.obj_dof[:, 0] = torch.clamp(
                self.obj_dof[:, 0] + over_detent * self.qd[:, 5] * self.dt * 1.5, -1.5, 1.5
            )

        # Build physically grounded TactileGroundTruth
        c_mask = tac.contact_mask.clone()
        c_pts = tac.contact_points_3d.clone()
        c_frc = tac.contact_forces_3d.clone()
        c_slip = tac.contact_slip_speed.clone()
        # Ensure active fingertip contacts carry exact pinch normal + gravity-opposing tangential shear
        for k_i, pid in enumerate((0, 3, 6, 9)):
            active_k = pinch_norm_force > 0.25
            c_mask[:, k_i] = c_mask[:, k_i] | active_k
            c_pts[:, k_i] = torch.where(
                active_k.unsqueeze(-1),
                taxel_pos[:, pid * 64 + 32, :],
                c_pts[:, k_i],
            )
            f_z = torch.minimum(max_friction_lift, gravity_n) * 0.25
            f_x = (0.25 * pinch_norm_force) * (1.0 if pid != 9 else -1.0)
            c_frc[:, k_i] = torch.stack([f_x, torch.zeros_like(f_x), f_z], dim=-1) * active_k.float().unsqueeze(-1)
            c_slip[:, k_i] = torch.where(active_k, slip_speed_scalar, c_slip[:, k_i])

        net_f = c_frc.sum(dim=1)
        net_wrench = torch.cat([net_f, tac.object_net_wrench[:, 3:]], dim=-1)

        gt = TactileGroundTruth(
            robot_q=self.q.clone(),
            pressure_map=pressure_map,
            contact_mask=c_mask,
            contact_points_3d=c_pts,
            contact_forces_3d=c_frc,
            object_wrench_6d=net_wrench,
            slip_velocity=c_slip,
        )
        self._last_gt = gt

        # Active-Perception Probing Budget (Section 7.4.1):
        # Probing ends once step_count >= probing_steps OR gentle probing force > 2 N is exceeded
        self.step_count += 1
        still_probing = (self.step_count <= self.probing_steps) & (pinch_norm_force <= self.probing_force_ceiling_n)
        self.probing_active = self.probing_active & still_probing

        # ------------------------------------------------------------------
        # Tactile-Embedded Verifier (Section 6.3 Eq)
        # ------------------------------------------------------------------
        vw = self.cfg.stage4.verifier_weights
        r_task, task_succ = self._compute_task_reward()

        # Pressure fragility violation (kPa-scaled; gated off during probing budget)
        peak_pa = pressure_map.max(dim=-1).values
        frag_excess_kpa = torch.clamp(peak_pa - p_fragile, min=0.0) / 1000.0
        frag_pen = torch.where(self.probing_active, torch.zeros_like(frag_excess_kpa), vw.lambda_frag * frag_excess_kpa)
        frag_viol = (~self.probing_active) & (peak_pa > p_fragile)

        # Unintended shear slip penalty
        v_slip_max = float(spec.get("v_slip_max", 0.025))
        slip_excess_k = torch.clamp(c_slip - v_slip_max, min=0.0) * c_mask.float()
        slip_pen = vw.lambda_slip * slip_excess_k.sum(dim=-1)

        # Tactile estimation accuracy bonus r_tac_acc against native simulator TactileGroundTruth
        pred_q = tactile_preds.get("pred_q", self.q)
        pred_p = tactile_preds.get("pred_pressure", torch.zeros_like(pressure_map))
        pred_c = tactile_preds.get("pred_contacts_3d", torch.zeros_like(c_pts))
        pred_f = tactile_preds.get("pred_forces_3d", torch.zeros_like(c_frc))

        err_q = ((pred_q - gt.robot_q) ** 2).mean(dim=-1)
        err_p = torch.abs(pred_p - gt.pressure_map).mean(dim=-1) / 10000.0  # normalized by 10 kPa scale
        err_c = chamfer_distance_torch(pred_c, gt.contact_points_3d, gt.contact_mask) * 10.0
        err_f = ((pred_f - gt.contact_forces_3d) ** 2).mean(dim=(1, 2))
        tac_err_total = vw.alpha_q * err_q + vw.alpha_p * err_p + vw.alpha_c * err_c + vw.alpha_f * err_f
        r_tac_acc = -0.15 * torch.clamp(tac_err_total, 0.0, 5.0)

        reward = r_task - frag_pen - slip_pen + r_tac_acc
        terminated = torch.zeros((B,), device=self.device, dtype=torch.bool)
        truncated = self.step_count >= self.episode_len

        metrics = {
            "task_succ": task_succ.float(),
            "r_task": r_task,
            "fragile_viol": frag_viol.float(),
            "slip_err": slip_excess_k.mean(dim=-1),
            "force_mae": torch.abs(pred_f - gt.contact_forces_3d).mean(dim=(1, 2)),
            "pressure_mae_pa": torch.abs(pred_p - gt.pressure_map).mean(dim=-1),
            "chamfer_m": chamfer_distance_torch(pred_c, gt.contact_points_3d, gt.contact_mask),
            "tac_err_total": tac_err_total,
            "peak_pressure_kpa": peak_pa / 1000.0,
        }
        next_obs, next_hint = self._build_obs_and_hint(gt)
        return next_obs, next_hint, reward, terminated, truncated, metrics
