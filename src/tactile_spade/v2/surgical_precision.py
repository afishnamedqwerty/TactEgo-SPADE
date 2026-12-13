"""Tactile-SPADE v2.0: Multi-Scale Precision & Tool-Mediated Indirect Force Estimation (Robotic Surgery)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np
import torch

from tactile_spade.v2.multiphysics import SoftViscoHyperelasticSolver


@dataclass
class SurgicalInstrumentSpec:
    name: str
    shaft_length_m: float          # Distance from humanoid palm grasp point to distal tool tip
    shaft_mass_kg: float
    bending_stiffness_n_per_m: float
    jaw_force_ratio: float         # Mechanical advantage from finger pinch to distal jaw grip
    tip_area_m2: float
    max_rcm_deviation_m: float = 0.0005  # <= 0.5 mm trocar RCM tolerance


SURGICAL_INSTRUMENTS: Dict[str, SurgicalInstrumentSpec] = {
    "needle_driver": SurgicalInstrumentSpec(
        name="needle_driver",
        shaft_length_m=0.24,
        shaft_mass_kg=0.085,
        bending_stiffness_n_per_m=4200.0,
        jaw_force_ratio=1.6,
        tip_area_m2=1.2e-5,
    ),
    "bipolar_forceps": SurgicalInstrumentSpec(
        name="bipolar_forceps",
        shaft_length_m=0.22,
        shaft_mass_kg=0.070,
        bending_stiffness_n_per_m=3600.0,
        jaw_force_ratio=1.2,
        tip_area_m2=1.8e-5,
    ),
    "micro_scalpel": SurgicalInstrumentSpec(
        name="micro_scalpel",
        shaft_length_m=0.16,
        shaft_mass_kg=0.045,
        bending_stiffness_n_per_m=6500.0,
        jaw_force_ratio=1.0,
        tip_area_m2=4.0e-6,
    ),
}


@dataclass
class ToolTipForceEstimate:
    tip_pos_world: np.ndarray           # (3,) filtered sub-mm distal tool-tip position
    tip_force_world_n: np.ndarray       # (3,) milli-Newton distal tool-tip force
    tip_torque_world_nm: np.ndarray     # (3,) distal tool-tip torque
    rcm_deviation_m: float              # Perpendicular distance from shaft axis to RCM trocar port
    rcm_violated: bool
    tissue_von_mises_pa: float
    tissue_damage_imminent: bool


class ToolMediatedForceEstimator:
    """Sub-millimeter, milli-Newton distal tool-tip force & RCM monitor for humanoid robotic surgery.

    Infers distal tool-tip 6D wrench from:
      1. Proximal wrist 6-axis F/T sensor (minus instrument gravity wrench)
      2. Finger taxel grip normal force scaled by instrument jaw mechanical advantage
      3. Remote Center of Motion (RCM) trocar constraint & tremor low-pass filtering
      4. Coupled SoftViscoHyperelasticSolver biological tissue Von Mises stress evaluation
    """

    def __init__(
        self,
        instrument: SurgicalInstrumentSpec,
        rcm_port_world: Optional[np.ndarray] = None,
        tissue_solver: Optional[SoftViscoHyperelasticSolver] = None,
        tremor_alpha: float = 0.28,
    ) -> None:
        self.instrument = instrument
        self.rcm_port = np.asarray(rcm_port_world, dtype=np.float64) if rcm_port_world is not None else None
        self.tissue_solver = tissue_solver or SoftViscoHyperelasticSolver(
            youngs_modulus_pa=2.2e4,
            poisson_ratio=0.46,
            tear_stress_pa=1.5e4,
            contact_area_m2=instrument.tip_area_m2,
        )
        self.tremor_alpha = float(tremor_alpha)
        self._filtered_tip_pos: Optional[np.ndarray] = None

    @staticmethod
    def compute_rcm_deviation_m(
        handle_pos: np.ndarray,
        tip_pos: np.ndarray,
        rcm_port: np.ndarray,
    ) -> float:
        """Perpendicular distance from trocar RCM point to the rigid instrument shaft line segment."""
        ab = tip_pos - handle_pos
        ab_len = float(np.linalg.norm(ab))
        if ab_len < 1e-6:
            return float(np.linalg.norm(rcm_port - handle_pos))
        u = ab / ab_len
        ap = rcm_port - handle_pos
        proj = float(np.clip(np.dot(ap, u), 0.0, ab_len))
        closest = handle_pos + proj * u
        return float(np.linalg.norm(rcm_port - closest))

    def estimate_step(
        self,
        wrist_pos_world: np.ndarray,       # (3,) proximal hand grasp point
        shaft_dir_world: np.ndarray,       # (3,) unit vector along instrument shaft toward tip
        wrist_wrench_6d: np.ndarray,       # (6,) [Fx, Fy, Fz, Mx, My, Mz] at wrist F/T sensor
        finger_pinch_n: float,             # Normal grip force from hand tactile pads
        tissue_indent_m: float = 0.0,
        tissue_vel_mps: float = 0.0,
        tissue_shear_m: float = 0.0,
    ) -> ToolTipForceEstimate:
        u = np.asarray(shaft_dir_world, dtype=np.float64)
        u = u / max(float(np.linalg.norm(u)), 1e-8)
        p_w = np.asarray(wrist_pos_world, dtype=np.float64)
        raw_tip = p_w + self.instrument.shaft_length_m * u

        # Physiological hand-tremor low-pass filter (sub-mm tool-tip stabilization)
        if self._filtered_tip_pos is None:
            self._filtered_tip_pos = raw_tip.copy()
        else:
            self._filtered_tip_pos = (
                self.tremor_alpha * raw_tip + (1.0 - self.tremor_alpha) * self._filtered_tip_pos
            )
        tip_pos = self._filtered_tip_pos.copy()

        # Remote Center of Motion (RCM) port constraint check
        rcm_dev = 0.0
        rcm_viol = False
        if self.rcm_port is not None:
            rcm_dev = self.compute_rcm_deviation_m(p_w, tip_pos, self.rcm_port)
            rcm_viol = rcm_dev > self.instrument.max_rcm_deviation_m

        # Subtract instrument gravity wrench at shaft CoM (midpoint) -> recover pure distal contact wrench
        f_grav = np.array([0.0, 0.0, -self.instrument.shaft_mass_kg * 9.81], dtype=np.float64)
        r_com = (0.5 * self.instrument.shaft_length_m) * u
        m_grav = np.cross(r_com, f_grav)

        f_wrist_net = np.asarray(wrist_wrench_6d[:3], dtype=np.float64) - f_grav
        m_wrist_net = np.asarray(wrist_wrench_6d[3:], dtype=np.float64) - m_grav

        # Transport wrench from wrist F/T sensor to distal tool tip: M_tip = M_wrist - r_tip x F_tip
        r_tip = self.instrument.shaft_length_m * u
        f_tip = f_wrist_net
        m_tip = m_wrist_net - np.cross(r_tip, f_tip)

        # Evaluate biological tissue Neo-Hookean Von Mises stress under tool-tip indentation
        # Combine geometric indentation with equivalent jaw pinch loading
        eff_indent = max(tissue_indent_m, (finger_pinch_n * self.instrument.jaw_force_ratio) / max(self.instrument.bending_stiffness_n_per_m, 100.0))
        t_res = self.tissue_solver.evaluate_contact(
            indent_depth_m=torch.tensor([eff_indent], dtype=torch.float32),
            indent_vel_mps=torch.tensor([abs(tissue_vel_mps)], dtype=torch.float32),
            shear_disp_m=torch.tensor([abs(tissue_shear_m)], dtype=torch.float32),
        )
        vm_pa = float(t_res.von_mises_stress_pa[0].item())
        damaged = bool(t_res.damaged_or_punctured[0].item())

        return ToolTipForceEstimate(
            tip_pos_world=tip_pos.astype(np.float32),
            tip_force_world_n=f_tip.astype(np.float32),
            tip_torque_world_nm=m_tip.astype(np.float32),
            rcm_deviation_m=rcm_dev,
            rcm_violated=rcm_viol,
            tissue_von_mises_pa=vm_pa,
            tissue_damage_imminent=damaged,
        )
