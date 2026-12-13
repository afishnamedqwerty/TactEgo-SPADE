"""Tactile-SPADE v2.0: GPU-Vectorized Multi-Physics Beyond Rigid Primitives.

Implements three non-rigid physics solvers for general-purpose household & surgical tasks:
  1. ThinShellClothSolver: XPBD membrane with stretch constraints & plastic tear threshold
     (plastic garbage bags, dishcloths, bedsheets, surgical sutures).
  2. SoftViscoHyperelasticSolver: Neo-Hookean + Kelvin-Voigt soft-body FEM/MPM surrogate with
     Von Mises stress & puncture/tear fracture (sponges, cushions, biological surgical tissue).
  3. ViscousSurfaceFilmSolver: 2D spatial surface fluid/contaminant film wiped by normal-pressure-
     weighted tangential shear sweeps (wet/soapy kitchen counters, plates, surgical irrigation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import torch


@dataclass
class ClothStepResult:
    positions: torch.Tensor         # (B, N_v, 3) meters
    max_tensile_stress_pa: torch.Tensor  # (B,)
    torn: torch.Tensor              # (B,) bool
    reaction_force: torch.Tensor    # (B, 3) Newtons on grasping hand


class ThinShellClothSolver:
    """XPBD thin-shell cloth / bag / suture solver with stretch-stress tear detection."""

    def __init__(
        self,
        num_envs: int,
        grid_nx: int = 6,
        grid_ny: int = 6,
        size_xy: Tuple[float, float] = (0.30, 0.30),
        thickness_m: float = 0.001,
        youngs_modulus_pa: float = 2.5e5,
        tear_stress_pa: float = 4.5e4,
        mass_kg: float = 0.04,
        device: str = "cpu",
    ) -> None:
        self.num_envs = num_envs
        self.nx = grid_nx
        self.ny = grid_ny
        self.n_verts = grid_nx * grid_ny
        self.thickness_m = thickness_m
        self.youngs_modulus_pa = youngs_modulus_pa
        self.tear_stress_pa = tear_stress_pa
        self.device = torch.device(device)

        # Build rest grid and structural + shear edge list
        xs = torch.linspace(-size_xy[0] * 0.5, size_xy[0] * 0.5, grid_nx, device=self.device)
        ys = torch.linspace(-size_xy[1] * 0.5, size_xy[1] * 0.5, grid_ny, device=self.device)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        rest = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.zeros(self.n_verts, device=self.device)], dim=-1)
        self.rest_local = rest  # (N_v, 3)

        edges = []
        for i in range(grid_nx):
            for j in range(grid_ny):
                u = i * grid_ny + j
                if i + 1 < grid_nx:
                    edges.append((u, (i + 1) * grid_ny + j))
                if j + 1 < grid_ny:
                    edges.append((u, i * grid_ny + (j + 1)))
                if i + 1 < grid_nx and j + 1 < grid_ny:
                    edges.append((u, (i + 1) * grid_ny + (j + 1)))
        self.edge_u = torch.tensor([e[0] for e in edges], device=self.device, dtype=torch.long)
        self.edge_v = torch.tensor([e[1] for e in edges], device=self.device, dtype=torch.long)
        self.rest_lengths = torch.linalg.norm(rest[self.edge_u] - rest[self.edge_v], dim=-1)  # (E,)
        self.edge_intact = torch.ones((num_envs, len(edges)), device=self.device, dtype=torch.bool)

        self.inv_mass = torch.full((num_envs, self.n_verts), self.n_verts / max(mass_kg, 0.005), device=self.device)
        self.pos = rest.unsqueeze(0).expand(num_envs, -1, -1).clone()
        self.vel = torch.zeros_like(self.pos)

    def reset(self, origin: torch.Tensor) -> None:
        """Reset cloth sheet centered at origin (B, 3)."""
        self.pos = self.rest_local.unsqueeze(0) + origin.to(self.device).unsqueeze(1)
        self.vel.zero_()
        self.edge_intact.fill_(True)

    @torch.no_grad()
    def step(
        self,
        dt: float,
        pinned_indices: Tuple[int, ...],
        pinned_targets: torch.Tensor,  # (B, len(pinned_indices), 3)
        payload_force_z: Optional[torch.Tensor] = None,  # (B,) e.g. garbage weight inside bag
        xpbd_iters: int = 4,
    ) -> ClothStepResult:
        B = self.num_envs
        g = torch.tensor([0.0, 0.0, -9.81], device=self.device)
        self.vel = 0.96 * self.vel + g.view(1, 1, 3) * dt
        if payload_force_z is not None:
            # Distribute payload weight onto bottom/center vertices
            center_idx = self.n_verts // 2
            self.vel[:, center_idx, 2] -= (payload_force_z.to(self.device) * self.inv_mass[:, center_idx]) * dt

        prev_pos = self.pos.clone()
        self.pos = self.pos + self.vel * dt

        # Enforce grasped anchor vertices (bimanual / unimanual pinch handles)
        p_idx = torch.tensor(pinned_indices, device=self.device, dtype=torch.long)
        self.pos[:, p_idx, :] = pinned_targets.to(self.device)

        # XPBD distance constraint projection + tensile stress computation
        compliance = 1.0 / max(self.youngs_modulus_pa * self.thickness_m, 1.0)
        alpha_tilde = compliance / max(dt * dt, 1e-8)

        max_stress = torch.zeros((B,), device=self.device)
        for _ in range(xpbd_iters):
            p_u = self.pos[:, self.edge_u, :]  # (B, E, 3)
            p_v = self.pos[:, self.edge_v, :]
            diff = p_u - p_v
            dist = torch.linalg.norm(diff, dim=-1)  # (B, E)
            strain = torch.clamp((dist - self.rest_lengths.unsqueeze(0)) / torch.clamp(self.rest_lengths.unsqueeze(0), min=1e-5), min=0.0)
            stress = strain * self.youngs_modulus_pa * self.edge_intact.float()
            max_stress = torch.maximum(max_stress, stress.max(dim=-1).values)

            # Plastic rupture when local tensile stress exceeds tear_stress_pa
            newly_torn = stress > self.tear_stress_pa
            self.edge_intact = self.edge_intact & (~newly_torn)

            C = (dist - self.rest_lengths.unsqueeze(0)) * self.edge_intact.float()
            n_dir = diff / torch.clamp(dist.unsqueeze(-1), min=1e-6)
            w_u = self.inv_mass[:, self.edge_u]
            w_v = self.inv_mass[:, self.edge_v]
            dlam = -C / (w_u + w_v + alpha_tilde)
            corr = (dlam.unsqueeze(-1) * n_dir) * 0.25  # damped Jacobi XPBD accumulation

            self.pos.scatter_add_(1, self.edge_u.view(1, -1, 1).expand(B, -1, 3), corr * w_u.unsqueeze(-1))
            self.pos.scatter_add_(1, self.edge_v.view(1, -1, 1).expand(B, -1, 3), -corr * w_v.unsqueeze(-1))
            self.pos[:, p_idx, :] = pinned_targets.to(self.device)

        self.vel = (self.pos - prev_pos) / max(dt, 1e-5)
        # Estimate total reaction force felt at pinned grasp handles
        total_w = torch.zeros((B, 3), device=self.device)
        total_w[:, 2] = (self.n_verts / self.inv_mass[:, 0]) * 9.81 + (payload_force_z.to(self.device) if payload_force_z is not None else 0.0)
        torn = (~self.edge_intact).any(dim=-1)
        return ClothStepResult(
            positions=self.pos.clone(),
            max_tensile_stress_pa=max_stress,
            torn=torn,
            reaction_force=total_w,
        )


@dataclass
class SoftBodyStepResult:
    deformation_m: torch.Tensor       # (B,) indentation depth
    normal_force_n: torch.Tensor      # (B,) viscoelastic Neo-Hookean normal response
    von_mises_stress_pa: torch.Tensor # (B,) peak local Von Mises stress
    damaged_or_punctured: torch.Tensor  # (B,) bool


class SoftViscoHyperelasticSolver:
    """Neo-Hookean + Kelvin-Voigt soft-body FEM/MPM surrogate for sponges, cushions, and biological tissue.

    Computes nonlinear hyperelastic reaction stress & Von Mises equivalent stress under tool/finger
    indentation (normal + tangential shear) and flags tissue puncture/damage when sigma_vM > tear_stress_pa.
    """

    def __init__(
        self,
        youngs_modulus_pa: float = 2.5e4,  # Soft biological tissue ~10-50 kPa; sponge ~50-150 kPa
        poisson_ratio: float = 0.45,       # Nearly incompressible tissue
        damping_pa_s: float = 800.0,
        thickness_m: float = 0.035,
        tear_stress_pa: float = 1.8e4,     # Tissue damage / vessel puncture threshold
        contact_area_m2: float = 1.2e-4,   # e.g. fingertip or surgical instrument jaw area
    ) -> None:
        self.E = float(youngs_modulus_pa)
        self.nu = float(min(max(poisson_ratio, 0.05), 0.49))
        self.mu_lame = self.E / (2.0 * (1.0 + self.nu))
        self.damping_pa_s = float(damping_pa_s)
        self.thickness_m = float(max(thickness_m, 0.004))
        self.tear_stress_pa = float(tear_stress_pa)
        self.contact_area_m2 = float(contact_area_m2)

    @torch.no_grad()
    def evaluate_contact(
        self,
        indent_depth_m: torch.Tensor,      # (B,) >= 0
        indent_vel_mps: torch.Tensor,      # (B,)
        shear_disp_m: torch.Tensor,        # (B,) >= 0 tangential stretch
    ) -> SoftBodyStepResult:
        """Evaluate Neo-Hookean compressive + shear Cauchy stress and Von Mises damage criterion."""
        d = torch.clamp(indent_depth_m, min=0.0, max=self.thickness_m * 0.85)
        # Principal stretch ratio lambda = 1 - d / H in (0.15, 1.0]
        lam = torch.clamp(1.0 - d / self.thickness_m, min=0.15, max=1.0)
        # Uniaxial incompressible Neo-Hookean compressive stress: sigma_n = mu * (1/lam^2 - lam) + eta * eps_dot
        eps_dot = indent_vel_mps / self.thickness_m
        sigma_n = torch.clamp(self.mu_lame * (1.0 / (lam * lam) - lam) + self.damping_pa_s * eps_dot, min=0.0)
        sigma_n = torch.where(d > 0.0, sigma_n, torch.zeros_like(sigma_n))

        # Tangential shear stress tau = mu * gamma
        gamma = torch.clamp(shear_disp_m / self.thickness_m, min=0.0, max=2.0)
        tau_shear = self.mu_lame * gamma * (d > 0.0).float()

        # Von Mises equivalent stress: sqrt(sigma_n^2 + 3 * tau^2)
        von_mises = torch.sqrt(sigma_n * sigma_n + 3.0 * tau_shear * tau_shear + 1e-12)
        damaged = von_mises > self.tear_stress_pa
        force_n = sigma_n * self.contact_area_m2
        return SoftBodyStepResult(
            deformation_m=d,
            normal_force_n=force_n,
            von_mises_stress_pa=von_mises,
            damaged_or_punctured=damaged,
        )


@dataclass
class SurfaceFilmStepResult:
    film_grid: torch.Tensor           # (B, H, W) remaining contaminant/fluid thickness in [0, 1]
    cleanliness_ratio: torch.Tensor   # (B,) fraction of surface cleaned in [0, 1]


class ViscousSurfaceFilmSolver:
    """2D spatial viscous surface film (water/soap/grease/blood) wiped by normal-pressure-weighted shear sweep."""

    def __init__(
        self,
        num_envs: int,
        grid_h: int = 16,
        grid_w: int = 16,
        bounds_xy: Tuple[float, float, float, float] = (-0.30, 0.30, -0.25, 0.25),
        viscosity_pa_s: float = 0.005,
        device: str = "cpu",
    ) -> None:
        self.num_envs = num_envs
        self.H = grid_h
        self.W = grid_w
        self.bounds = bounds_xy
        self.viscosity_pa_s = viscosity_pa_s
        self.device = torch.device(device)

        xs = torch.linspace(bounds_xy[0], bounds_xy[1], grid_w, device=self.device)
        ys = torch.linspace(bounds_xy[2], bounds_xy[3], grid_h, device=self.device)
        self.yy, self.xx = torch.meshgrid(ys, xs, indexing="ij")  # (H, W)
        self.film = torch.ones((num_envs, grid_h, grid_w), device=self.device, dtype=torch.float32)

    def reset(self, initial_coverage: float = 1.0) -> None:
        self.film.fill_(float(initial_coverage))

    @torch.no_grad()
    def step_wipe(
        self,
        wiper_xy: torch.Tensor,          # (B, 2) world xy of sponge/rag/suction tip
        wiper_radius_m: float,
        normal_pressure_pa: torch.Tensor,  # (B,) applied wiping pressure (Pa)
        shear_speed_mps: torch.Tensor,     # (B,) tangential wiping speed (m/s)
        dt: float,
    ) -> SurfaceFilmStepResult:
        """Remove surface film proportionally to (normal_pressure * shear_speed / viscosity) inside wiper footprint."""
        wx = wiper_xy[:, 0].view(-1, 1, 1).to(self.device)
        wy = wiper_xy[:, 1].view(-1, 1, 1).to(self.device)
        dist2 = (self.xx.unsqueeze(0) - wx) ** 2 + (self.yy.unsqueeze(0) - wy) ** 2
        footprint = torch.exp(-dist2 / max(2.0 * (wiper_radius_m ** 2), 1e-6))

        # Archard/viscous wiping clearance rate: requires BOTH normal contact pressure AND tangential motion
        p_norm = torch.clamp(normal_pressure_pa.to(self.device) / 4000.0, 0.0, 3.0).view(-1, 1, 1)
        v_norm = torch.clamp(shear_speed_mps.to(self.device) / 0.15, 0.0, 3.0).view(-1, 1, 1)
        visc_factor = 1.0 / (1.0 + 40.0 * self.viscosity_pa_s)
        removal = footprint * p_norm * v_norm * visc_factor * dt * 6.0
        self.film = torch.clamp(self.film - removal, 0.0, 1.0)
        cleanliness = 1.0 - self.film.mean(dim=(1, 2))
        return SurfaceFilmStepResult(film_grid=self.film.clone(), cleanliness_ratio=cleanliness)
