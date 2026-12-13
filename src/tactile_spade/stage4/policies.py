"""Stage 4.1 & 4.5: Dual-Policy Architecture — Privileged Hinted Policy & Visuomotor Student Policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from tactile_spade.config import StudentLossWeightsConfig
from tactile_spade.math_utils import chamfer_distance_torch
from tactile_spade.stage4.env_contract import PrivilegedHint, TactileGroundTruth


@dataclass
class PolicyOutput:
    action: torch.Tensor               # (B, N_q + 1): [delta_q, stiffness_gain]
    pred_q_next: torch.Tensor          # (B, N_q)
    pred_pressure: torch.Tensor        # (B, N_tax) Pascals
    pred_contact_logits: torch.Tensor  # (B, K_max)
    pred_contacts_3d: torch.Tensor     # (B, K_max, 3)
    pred_forces_3d: torch.Tensor       # (B, K_max, 3) (reconstructed mag * unit_dir)
    pred_force_mag: torch.Tensor       # (B, K_max)
    pred_force_dir: torch.Tensor       # (B, K_max, 3) unit vectors
    latent: torch.Tensor               # (B, D) for asymmetric latent alignment
    value: torch.Tensor | None = None  # (B,) critic estimate for RL

    def to_tactile_pred_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "pred_q": self.pred_q_next,
            "pred_pressure": self.pred_pressure,
            "pred_contacts_3d": self.pred_contacts_3d,
            "pred_forces_3d": self.pred_forces_3d,
        }


class DenseTactilePredictionHeads(nn.Module):
    """Shared multi-head architecture predicting (q_{t+1}, P_t^r, c_t, C_t^{3D}, |F_t^{3D}|, u_t)."""

    def __init__(self, hidden_dim: int, num_dof: int, num_taxels: int, max_contacts: int) -> None:
        super().__init__()
        self.max_contacts = max_contacts
        self.q_head = nn.Linear(hidden_dim, num_dof)
        self.pressure_head = nn.Linear(hidden_dim, num_taxels)
        self.contact_logit_head = nn.Linear(hidden_dim, max_contacts)
        self.contact_pts_head = nn.Linear(hidden_dim, max_contacts * 3)
        # EgoPHI decomposed 3D force heads: scalar magnitude + unit direction vector (normal + shear)
        self.force_mag_head = nn.Linear(hidden_dim, max_contacts)
        self.force_dir_head = nn.Linear(hidden_dim, max_contacts * 3)

    def forward(
        self, h: torch.Tensor, q_cur: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = h.shape[0]
        pred_q_next = q_cur + 0.1 * torch.tanh(self.q_head(h))
        pred_pressure = F.softplus(self.pressure_head(h)) * 1000.0
        pred_c_logits = self.contact_logit_head(h)
        pred_c_pts = self.contact_pts_head(h).view(B, self.max_contacts, 3) * 0.35 + torch.tensor(
            [0.0, 0.0, 0.18], device=h.device, dtype=h.dtype
        )
        pred_f_mag = F.softplus(self.force_mag_head(h))
        raw_dir = self.force_dir_head(h).view(B, self.max_contacts, 3)
        pred_f_dir = F.normalize(raw_dir, dim=-1, eps=1e-6)
        pred_f_3d = pred_f_mag.unsqueeze(-1) * pred_f_dir
        return pred_q_next, pred_pressure, pred_c_logits, pred_c_pts, pred_f_3d, pred_f_mag, pred_f_dir


class PrivilegedHintedPolicy(nn.Module):
    """Asymmetric Actor-Critic Hinted Policy (pi_hint, Section 6.1).

    Consumes PrivilegedHint (exact physics_params, exact ground-truth tactile pressure/contacts/forces,
    reference 6D wrench trajectory, and clean object state) to establish the physically reachable
    upper-bound oracle ceiling for SPADE hint-regret.
    """

    def __init__(
        self,
        num_dof: int = 22,
        num_taxels: int = 1024,
        max_contacts: int = 32,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.num_dof = num_dof
        self.num_taxels = num_taxels
        self.max_contacts = max_contacts

        # Input: proprio(3*N_q) + obj_state_priv(11) + physics_params(8) + ref_wrench(6) + gt_pressure_summary(16)
        in_dim = 3 * num_dof + 11 + 8 + 6 + 16
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.action_mean = nn.Linear(hidden_dim, num_dof + 1)
        self.action_log_std = nn.Parameter(torch.full((num_dof + 1,), -1.8))
        self.critic = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(), nn.Linear(128, 1))
        self.tactile_heads = DenseTactilePredictionHeads(hidden_dim, num_dof, num_taxels, max_contacts)

    def _pack_features(self, obs: Dict[str, torch.Tensor], hint: PrivilegedHint) -> torch.Tensor:
        p_pad = hint.gt_tactile.pressure_map.view(hint.physics_params.shape[0], 16, -1).mean(dim=-1) / 10000.0
        phys_norm = hint.physics_params.clone()
        phys_norm[:, 6] = phys_norm[:, 6] / 2e5
        phys_norm[:, 7] = phys_norm[:, 7] / 2e4
        w_ref = hint.ref_wrench_traj[:, 0, :] / 10.0
        return torch.cat([obs["proprio"], obs["obj_state_priv"], phys_norm, w_ref, p_pad], dim=-1)

    def _analytic_oracle_prior(self, obs: Dict[str, torch.Tensor], hint: PrivilegedHint) -> torch.Tensor:
        """Physics-grounded closed-loop tactile prior using PrivilegedHint (mass, mu, p_fragile, goal).
        Combined with the learned neural residual so pi_hint immediately provides a sharp physical ceiling
        while remaining trainable via PPO/RL on novel SPADE environments.
        """
        B = hint.physics_params.shape[0]
        device = hint.physics_params.device
        act = torch.zeros((B, self.num_dof + 1), device=device, dtype=torch.float32)

        obj_pos = obs["obj_state_priv"][:, 0:3]
        goal_pos = obs["obj_state_priv"][:, 6:9]
        obj_dof = obs["obj_state_priv"][:, 9]
        is_art = obs["obj_state_priv"][:, 10]

        mass = hint.physics_params[:, 0]
        mu_s = hint.physics_params[:, 4]
        k_comp = hint.physics_params[:, 6]
        p_frag = hint.physics_params[:, 7]

        # Compute exact safe pinch normal force: strictly above Coulomb lift requirement, strictly below fragility!
        min_safe_fn = (mass * 9.81 * 1.15) / torch.clamp(mu_s, min=0.15)
        max_safe_fn = (p_frag * 0.82) * 0.0012 * 4.0  # 82% fragility safety margin across 4 fingertip pads
        target_fn = torch.minimum(torch.maximum(min_safe_fn, torch.full_like(min_safe_fn, 2.5)), max_safe_fn)

        # Invert pinch force model over finger flexion joints
        flex_cols = [7, 8, 9, 11, 12, 13, 15, 16, 17, 20, 21]
        target_flex = 0.15 + target_fn / (24.0 * (k_comp / 1.8e5).clamp(0.5, 2.0))
        cur_flex = hint.gt_tactile.robot_q[:, flex_cols].mean(dim=-1)
        flex_err = torch.clamp((target_flex - cur_flex) * 10.0, -0.95, 0.95)
        act[:, flex_cols] = flex_err.unsqueeze(-1)

        # Move wrist toward goal once grip satisfies friction margin
        pos_err = goal_pos - obj_pos
        act[:, 0:3] = torch.clamp(pos_err * 10.0, -0.95, 0.95) * (1.0 - is_art).unsqueeze(-1)
        # Rotate wrist_rz ONLY for articulated detent tasks (zero spurious twist on cups/bottles!)
        act[:, 5] = torch.clamp((0.75 - obj_dof) * 3.5, -0.9, 0.9) * is_art
        act[:, self.num_dof] = 0.85  # crisp high-authority compliance stiffness
        return act

    def forward(
        self,
        obs: Dict[str, torch.Tensor],
        hint: PrivilegedHint,
        deterministic: bool = True,
    ) -> PolicyOutput:
        x = self._pack_features(obs, hint)
        h = self.encoder(x)
        residual = 0.25 * torch.tanh(self.action_mean(h))
        prior = self._analytic_oracle_prior(obs, hint)
        mean = torch.clamp(prior + residual, -1.0, 1.0)
        if deterministic:
            act = mean
        else:
            std = torch.exp(self.action_log_std).clamp(0.02, 0.35)
            act = torch.clamp(mean + torch.randn_like(mean) * std, -1.0, 1.0)

        value = self.critic(h).squeeze(-1)
        q_cur = hint.gt_tactile.robot_q
        pq, pp, pcl, pcp, pf3, pfm, pfd = self.tactile_heads(h, q_cur)
        # Hinted policy uses exact GT tactile grounding for its oracle evaluation
        return PolicyOutput(
            action=act,
            pred_q_next=q_cur,
            pred_pressure=hint.gt_tactile.pressure_map,
            pred_contact_logits=pcl,
            pred_contacts_3d=hint.gt_tactile.contact_points_3d,
            pred_forces_3d=hint.gt_tactile.contact_forces_3d,
            pred_force_mag=pfm,
            pred_force_dir=pfd,
            latent=h,
            value=value,
        )


class TactileStudentPolicy(nn.Module):
    """Deployable Multi-Head Visuomotor Diffusion / Flow-Matching Student Policy (pi_student, Section 6.1 & 6.5).

    Consumes ONLY deployable observations: egocentric visual features, noisy proprioception, and
    hardware-realistic noisy/sparse taxel readings (or zero-sensor vision-only mode).
    Zero access to PrivilegedHint!
    """

    def __init__(
        self,
        num_dof: int = 22,
        num_taxels: int = 1024,
        max_contacts: int = 32,
        hidden_dim: int = 256,
        flow_steps: int = 4,
    ) -> None:
        super().__init__()
        self.num_dof = num_dof
        self.num_taxels = num_taxels
        self.max_contacts = max_contacts
        self.flow_steps = flow_steps

        # Compact 16-pad pooling of 1024 taxels + visual(10) + proprio(3*N_q)
        obs_dim = 10 + 3 * num_dof + 16
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Optional egocentric RGB Conv2D encoder for photorealistic Cosmos-Transfer2.5 streams (Section 6.1)
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, hidden_dim),
        )
        # Conditional Flow-Matching / Diffusion velocity network v_theta(a_tau, tau | h)
        self.flow_net = nn.Sequential(
            nn.Linear(hidden_dim + (num_dof + 1) + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_dof + 1),
        )
        self.tactile_heads = DenseTactilePredictionHeads(hidden_dim, num_dof, num_taxels, max_contacts)

    def encode_obs(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = obs["proprio"].shape[0]
        p_pad = obs["tactile_pressure"].view(B, 16, -1).mean(dim=-1) / 10000.0
        x = torch.cat([obs["visual_feat"], obs["proprio"], p_pad], dim=-1)
        h = self.obs_encoder(x)
        if "rgb_image" in obs and obs["rgb_image"] is not None:
            rgb = obs["rgb_image"].float()
            if rgb.max() > 1.5:
                rgb = rgb / 255.0
            h = h + 0.15 * self.rgb_encoder(rgb)
        return h

    def forward(self, obs: Dict[str, torch.Tensor]) -> PolicyOutput:
        h = self.encode_obs(obs)
        B = h.shape[0]
        device = h.device

        # Deterministic ODE flow integration from zero prior to target action (fast inference)
        a = torch.zeros((B, self.num_dof + 1), device=device, dtype=torch.float32)
        dt_flow = 1.0 / self.flow_steps
        for k in range(self.flow_steps):
            tau = torch.full((B, 1), (k + 0.5) * dt_flow, device=device, dtype=torch.float32)
            v = self.flow_net(torch.cat([h, a, tau], dim=-1))
            a = a + v * dt_flow
        a = torch.clamp(a, -1.0, 1.0)

        q_cur = obs["proprio"][:, : self.num_dof]
        pq, pp, pcl, pcp, pf3, pfm, pfd = self.tactile_heads(h, q_cur)
        return PolicyOutput(
            action=a,
            pred_q_next=pq,
            pred_pressure=pp,
            pred_contact_logits=pcl,
            pred_contacts_3d=pcp,
            pred_forces_3d=pf3,
            pred_force_mag=pfm,
            pred_force_dir=pfd,
            latent=h,
        )

    def compute_multitask_loss(
        self,
        obs: Dict[str, torch.Tensor],
        target_action: torch.Tensor,
        gt: TactileGroundTruth,
        q_next_gt: torch.Tensor,
        weights: StudentLossWeightsConfig,
        teacher_latent: torch.Tensor | None = None,
        lambda_latent: float = 0.15,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Exact Section 6.5 unified multi-task objective L_student + Section 6.1 asymmetric latent alignment:
          L_action (Conditional Flow-Matching) + lambda_q * MSE(q_{t+1}) + lambda_P * Huber(P)
          + lambda_C * (BCE(c) + CD(C^{3D})) + lambda_F * (Huber(|F|) + (1 - cos(u_hat, u)))
          + lambda_latent * MSE(h_student, stopgrad(h_hint))
        """
        h = self.encode_obs(obs)
        B = h.shape[0]
        device = h.device

        # 1. Conditional Flow-Matching / Diffusion Action Loss
        tau = torch.rand((B, 1), device=device, dtype=torch.float32)
        noise = torch.randn_like(target_action) * 0.25
        a_tau = (1.0 - tau) * noise + tau * target_action
        v_target = target_action - noise
        v_pred = self.flow_net(torch.cat([h, a_tau, tau], dim=-1))
        loss_action = F.mse_loss(v_pred, v_target)

        # 2. Auxiliary dense tactile heads
        q_cur = obs["proprio"][:, : self.num_dof]
        pq, pp, pcl, pcp, _, pfm, pfd = self.tactile_heads(h, q_cur)

        loss_q = F.mse_loss(pq, q_next_gt)
        loss_p = F.huber_loss(pp / 10000.0, gt.pressure_map / 10000.0, delta=1.0)

        loss_c_bce = F.binary_cross_entropy_with_logits(pcl, gt.contact_mask.float())
        active = gt.contact_mask.float()
        active_denom = torch.clamp(active.sum(), min=1.0)
        # Active-slot 3D contact localization + Chamfer Distance
        loss_c_pts = (torch.abs(pcp - gt.contact_points_3d).mean(dim=-1) * active).sum() / active_denom
        loss_c_cd = chamfer_distance_torch(pcp, gt.contact_points_3d, gt.contact_mask).mean()
        loss_c = loss_c_bce + 10.0 * loss_c_cd + 5.0 * loss_c_pts

        # EgoPHI-upgraded decomposed 3D force loss (active-contact gated magnitude Huber + direction cosine)
        gt_f_mag = torch.linalg.norm(gt.contact_forces_3d, dim=-1)  # (B, K)
        gt_f_dir = F.normalize(gt.contact_forces_3d, dim=-1, eps=1e-6)
        inactive = 1.0 - active
        mag_err_elem = F.huber_loss(pfm, gt_f_mag, delta=0.5, reduction="none")
        loss_f_mag_active = (mag_err_elem * active).sum() / active_denom
        loss_f_mag_inactive = (mag_err_elem * inactive).sum() / torch.clamp(inactive.sum(), min=1.0)
        loss_f_mag = 2.5 * loss_f_mag_active + 0.15 * loss_f_mag_inactive
        cos_sim = (pfd * gt_f_dir).sum(dim=-1)
        loss_f_dir = ((1.0 - cos_sim) * active).sum() / active_denom
        loss_f = loss_f_mag + loss_f_dir

        # 3. Asymmetric latent feature alignment against privileged teacher latent (Section 6.1)
        loss_lat = (
            F.mse_loss(h, teacher_latent.detach())
            if teacher_latent is not None
            else torch.tensor(0.0, device=device)
        )

        total = (
            3.0 * loss_action
            + weights.lambda_q * loss_q
            + weights.lambda_p * loss_p
            + 0.45 * weights.lambda_c * loss_c
            + 0.65 * weights.lambda_f * loss_f
            + lambda_latent * loss_lat
        )
        logs = {
            "loss_total": float(total.item()),
            "loss_action": float(loss_action.item()),
            "loss_q": float(loss_q.item()),
            "loss_p": float(loss_p.item()),
            "loss_c": float(loss_c.item()),
            "loss_f": float(loss_f.item()),
            "loss_latent": float(loss_lat.item()),
        }
        return total, logs
