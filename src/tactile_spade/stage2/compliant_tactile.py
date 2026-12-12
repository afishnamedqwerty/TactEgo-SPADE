"""Stage 2C & Section 7.2: GPU Compliant Elastomer SDF Tactile Layer + Sensor Domain Randomization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import torch
import torch.nn.functional as F

from tactile_spade.config import CompliantTactileConfig
from tactile_spade.math_utils import AnalyticObjectSDF
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel


@dataclass
class CompliantTactileStepOutput:
    taxel_pressure_pa: torch.Tensor       # (B, N_tax) Pascals
    canonical_pressure_img: torch.Tensor  # (B, 16, 8, 8) Pascals
    taxel_forces_world: torch.Tensor      # (B, N_tax, 3) Newtons exerted ON object
    taxel_indentation_m: torch.Tensor     # (B, N_tax) meters (>= 0)
    taxel_slip_speed: torch.Tensor        # (B, N_tax) m/s tangential slip speed
    object_net_wrench: torch.Tensor       # (B, 6) [Fx, Fy, Fz, Mx, My, Mz]
    contact_points_3d: torch.Tensor       # (B, K_max, 3) top-K active 3D contacts
    contact_normals_3d: torch.Tensor      # (B, K_max, 3) unit surface normals
    contact_forces_3d: torch.Tensor       # (B, K_max, 3) 3D normal + shear forces (N)
    contact_mask: torch.Tensor            # (B, K_max) bool
    contact_link_ids: torch.Tensor        # (B, K_max) int16
    contact_slip_speed: torch.Tensor      # (B, K_max) m/s


class GPUCompliantSDFTacLayer:
    """Vectorized GPU Compliant Elastomer Tactile Layer (Section 4.3 & 7.2).

    Evaluates object SDF at all N_tax = 1024 taxels at 120-240 Hz:
      - Indentation: delta_m = max(0, -SDF_O(x_m^r))
      - Hunt-Crossley nonlinear viscoelastic normal pressure:
            p_{n,m} = max(0, E_eff * delta_m^(3/2) * (1 + alpha_d * delta_dot_m))
      - Regularized tangential Coulomb shear traction:
            p_{t,m} = -min(mu * p_{n,m}, k_t * ||v_{t,m}||) * v_{t,m} / (||v_{t,m}|| + eps)
      - Integrates nodal forces A_m^r * (p_{n,m} * n_m + p_{t,m}) into rigid-body wrench accumulator.
    """

    def __init__(
        self,
        robot: RobotHandURDFModel,
        cfg: CompliantTactileConfig,
        max_contacts: int = 32,
        device: str = "cpu",
    ) -> None:
        self.robot = robot
        self.cfg = cfg
        self.max_contacts = max_contacts
        self.device = torch.device(device)

        self.taxel_areas = torch.tensor(robot.taxels.areas, device=self.device, dtype=torch.float32)  # (N_tax,)
        self.taxel_link_ids = torch.tensor(robot.taxels.link_ids, device=self.device, dtype=torch.int16)
        self.num_pads = robot.taxels.num_pads
        self.grid_h = robot.taxels.grid_h
        self.grid_w = robot.taxels.grid_w

    def compute_tactile_step(
        self,
        taxel_pos: torch.Tensor,            # (B, N_tax, 3)
        taxel_vel: torch.Tensor,            # (B, N_tax, 3)
        obj_pos: torch.Tensor,              # (B, 3)
        obj_rot: torch.Tensor,              # (B, 3, 3)
        obj_vel_lin: torch.Tensor,          # (B, 3)
        obj_vel_ang: torch.Tensor,          # (B, 3)
        object_sdf: AnalyticObjectSDF,
        mu: torch.Tensor | float,           # (B,) or scalar
        youngs_eff: torch.Tensor | float | None = None,
        damping_alpha: torch.Tensor | float | None = None,
        shear_kt: torch.Tensor | float | None = None,
    ) -> CompliantTactileStepOutput:
        B, N_tax, _ = taxel_pos.shape
        device = taxel_pos.device

        sdf, grad_out = object_sdf.sdf_and_grad_world_torch(taxel_pos, obj_pos, obj_rot)
        # Inward normal pushing ON object is -grad_out
        n_in = -grad_out
        delta = torch.clamp(-sdf, min=0.0)  # (B, N_tax) indentation depth >= 0

        # Relative velocity of taxel w.r.t. object surface point: v_rel = v_taxel - (v_obj + omega x r)
        r_vec = taxel_pos - obj_pos.unsqueeze(1)  # (B, N_tax, 3)
        v_obj_pt = obj_vel_lin.unsqueeze(1) + torch.cross(obj_vel_ang.unsqueeze(1).expand_as(r_vec), r_vec, dim=-1)
        v_rel = taxel_vel - v_obj_pt

        # Normal indentation rate delta_dot = v_rel . n_in (positive when indenting deeper)
        delta_dot = (v_rel * n_in).sum(dim=-1)  # (B, N_tax)
        # Tangential velocity of taxel relative to object surface
        v_tang = v_rel - delta_dot.unsqueeze(-1) * n_in
        v_tang_norm = torch.linalg.norm(v_tang, dim=-1)  # (B, N_tax)

        E_eff = (
            torch.as_tensor(self.cfg.youngs_modulus_eff if youngs_eff is None else youngs_eff, device=device, dtype=torch.float32)
        )
        alpha_d = (
            torch.as_tensor(self.cfg.damping_alpha if damping_alpha is None else damping_alpha, device=device, dtype=torch.float32)
        )
        k_t = (
            torch.as_tensor(self.cfg.shear_stiffness_kt if shear_kt is None else shear_kt, device=device, dtype=torch.float32)
        )
        mu_t = torch.as_tensor(mu, device=device, dtype=torch.float32)
        if E_eff.ndim == 1:
            E_eff = E_eff.unsqueeze(1)
        if alpha_d.ndim == 1:
            alpha_d = alpha_d.unsqueeze(1)
        if k_t.ndim == 1:
            k_t = k_t.unsqueeze(1)
        if mu_t.ndim == 1:
            mu_t = mu_t.unsqueeze(1)

        # Hunt-Crossley nonlinear viscoelastic normal pressure (Pa)
        # p_{n,m} = max(0, E_eff * delta^{3/2} * (1 + alpha_d * delta_dot))
        p_n = torch.clamp(E_eff * (delta.clamp(min=0.0) ** 1.5) * torch.clamp(1.0 + alpha_d * delta_dot, min=0.1), min=0.0)
        p_n = torch.where(delta > 0.0, p_n, torch.zeros_like(p_n))

        # Regularized Coulomb tangential shear traction (Pa) exerted ON object along v_tang
        # Notice: force ON taxel opposes v_tang, so force ON object acts ALONG +v_tang!
        shear_mag = torch.minimum(mu_t * p_n, k_t * v_tang_norm)
        t_dir = v_tang / (v_tang_norm.unsqueeze(-1) + self.cfg.epsilon_vel)
        p_t_on_obj = shear_mag.unsqueeze(-1) * t_dir  # (B, N_tax, 3)

        # Integrate nodal forces F_m = A_m * (p_{n,m} * n_in + p_{t,m})
        areas = self.taxel_areas.to(device).view(1, N_tax, 1)
        f_on_obj = areas * (p_n.unsqueeze(-1) * n_in + p_t_on_obj)  # (B, N_tax, 3)

        # Net 6D object wrench: [sum F, sum r x F]
        net_f = f_on_obj.sum(dim=1)  # (B, 3)
        net_m = torch.cross(r_vec, f_on_obj, dim=-1).sum(dim=1)  # (B, 3)
        net_wrench = torch.cat([net_f, net_m], dim=-1)  # (B, 6)

        # Reshape into canonical 2D pad grid (B, 16, 8, 8)
        pressure_img = p_n.view(B, self.num_pads, self.grid_h, self.grid_w)

        # Select top-K_max active contact taxels per environment
        K = min(self.max_contacts, N_tax)
        top_p, top_idx = torch.topk(p_n, k=K, dim=1)  # (B, K)
        c_mask = top_p > 1.0  # > 1 Pa active contact

        idx3 = top_idx.unsqueeze(-1).expand(B, K, 3)
        c_pts = torch.gather(taxel_pos, dim=1, index=idx3)
        c_nrm = torch.gather(n_in, dim=1, index=idx3)
        c_frc = torch.gather(f_on_obj, dim=1, index=idx3)
        c_slip = torch.gather(v_tang_norm, dim=1, index=top_idx) * c_mask.float()
        lids_exp = self.taxel_link_ids.to(device).unsqueeze(0).expand(B, N_tax)
        c_lids = torch.where(c_mask, torch.gather(lids_exp, dim=1, index=top_idx), torch.full_like(top_idx, -1, dtype=torch.int16))

        return CompliantTactileStepOutput(
            taxel_pressure_pa=p_n,
            canonical_pressure_img=pressure_img,
            taxel_forces_world=f_on_obj,
            taxel_indentation_m=delta,
            taxel_slip_speed=v_tang_norm * (delta > 0.0).float(),
            object_net_wrench=net_wrench,
            contact_points_3d=c_pts * c_mask.unsqueeze(-1).float(),
            contact_normals_3d=c_nrm * c_mask.unsqueeze(-1).float(),
            contact_forces_3d=c_frc * c_mask.unsqueeze(-1).float(),
            contact_mask=c_mask,
            contact_link_ids=c_lids,
            contact_slip_speed=c_slip,
        )

    def apply_sensor_domain_randomization(
        self,
        pressure_img: torch.Tensor,
        sigma_blur: Optional[float] = None,
        dead_prob: Optional[float] = None,
        noise_std_pa: Optional[float] = None,
    ) -> torch.Tensor:
        """Section 7.2.2 Sensor Domain Randomization: spatial cross-talk blur, Gaussian noise, dead-taxel dropout."""
        B, C, H, W = pressure_img.shape
        device = pressure_img.device
        out = pressure_img.clone()

        # 1. Spatial cross-talk Gaussian blur kernel (sigma in [0.5, 2.0] taxels)
        sig = float(
            sigma_blur
            if sigma_blur is not None
            else torch.empty(1).uniform_(*self.cfg.dr_crosstalk_sigma).item()
        )
        ksize = 5
        coords = torch.arange(ksize, device=device, dtype=torch.float32) - (ksize - 1) * 0.5
        g1 = torch.exp(-(coords ** 2) / (2.0 * max(sig, 0.25) ** 2))
        g2 = torch.outer(g1, g1)
        g2 = g2 / g2.sum()
        kernel = g2.view(1, 1, ksize, ksize).expand(C, 1, ksize, ksize)
        out = F.conv2d(out, kernel, padding=ksize // 2, groups=C)

        # 2. Additive Gaussian taxel noise
        n_std = float(self.cfg.dr_taxel_noise_std_pa if noise_std_pa is None else noise_std_pa)
        if n_std > 0.0:
            out = out + torch.randn_like(out) * n_std

        # 3. Dead-taxel dropout (up to 10%)
        d_prob = float(self.cfg.dr_dead_taxel_prob if dead_prob is None else dead_prob)
        if d_prob > 0.0:
            alive = (torch.rand((B, C, H, W), device=device) > d_prob).float()
            out = out * alive

        return torch.clamp(out, min=0.0)
