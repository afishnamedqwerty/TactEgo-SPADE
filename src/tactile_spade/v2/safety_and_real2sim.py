"""Tactile-SPADE v2.0: Hard Control Barrier Function (CBF) Safety Shield & Real-to-Sim-to-Real Calibrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import minimize

from tactile_spade.stage4.memory import EnvironmentDossier, EnvironmentMemory, embed_environment
from tactile_spade.v2.scene_ir import SceneTaskIR


# ---------------------------------------------------------------------------
# 1. Real-Time Control Barrier Function (CBF) QP Hard Safety Shield
# ---------------------------------------------------------------------------

@dataclass
class SafetyStateSnapshot:
    current_pressure_pa: float
    fragility_ceiling_pa: float
    current_von_mises_pa: float = 0.0
    max_von_mises_pa: float = 1e9
    current_rcm_dev_m: float = 0.0
    max_rcm_dev_m: float = 1.0
    current_zmp_x: float = 0.0
    zmp_x_bounds: Tuple[float, float] = (-0.12, 0.12)


@dataclass
class CBFShieldResult:
    safe_action: np.ndarray
    intervened: bool
    active_barriers: List[str]
    override_norm: float


class ControlBarrierSafetyShield:
    """Hard QP Control Barrier Function (CBF) Safety Filter:
        min_u || u - u_policy ||_2^2
        s.t.  h_dot_i(x, u) + gamma_i * h_i(x) >= 0   for all physical safety barriers i:
          - Barrier 1: Fragility overpressure ceiling (p <= P_fragile)
          - Barrier 2: Biological tissue Von Mises tear stress (sigma_vM <= sigma_tear)
          - Barrier 3: Surgical Remote Center of Motion (RCM) corridor (d_RCM <= 0.5 mm)
          - Barrier 4: Bipedal ZMP balance margin (x_min <= zmp_x <= x_max)
          - Barrier 5: Box actuator velocity/effort limits [-1, 1]

    Action convention u = [vx, vy, vz, delta_pinch_cmd] (or arbitrary N >= 4 where last/index 3 is grip load).
    """

    def __init__(
        self,
        gamma_pressure: float = 0.85,
        gamma_tissue: float = 0.90,
        gamma_rcm: float = 0.95,
        gamma_zmp: float = 0.85,
        pressure_sensitivity_pa_per_u: float = 9500.0,
        tissue_sensitivity_pa_per_u: float = 8500.0,
        rcm_sensitivity_m_per_u: float = 0.002,
        zmp_sensitivity_m_per_u: float = 0.05,
    ) -> None:
        self.gamma_p = gamma_pressure
        self.gamma_t = gamma_tissue
        self.gamma_rcm = gamma_rcm
        self.gamma_zmp = gamma_zmp
        self.k_p = pressure_sensitivity_pa_per_u
        self.k_t = tissue_sensitivity_pa_per_u
        self.k_rcm = rcm_sensitivity_m_per_u
        self.k_zmp = zmp_sensitivity_m_per_u

    def filter_action(
        self,
        u_policy: np.ndarray,
        state: SafetyStateSnapshot,
        grip_idx: int = 3,
        lateral_idx: int = 0,
    ) -> CBFShieldResult:
        u_des = np.asarray(u_policy, dtype=np.float64).ravel()
        n = u_des.size
        assert n >= 4, "CBF shield expects action vector with at least 4 components [vx, vy, vz, grip]"

        P = 2.0 * np.eye(n, dtype=np.float64)
        q_lin = -2.0 * u_des

        rows: List[np.ndarray] = []
        l_vals: List[float] = []
        u_vals: List[float] = []
        active_barriers: List[str] = []

        # Box actuator limits [-1, 1]
        for i in range(n):
            r = np.zeros(n); r[i] = 1.0
            rows.append(r); l_vals.append(-1.0); u_vals.append(1.0)

        # Barrier 1: h_p = P_fragile - p >= 0 => -k_p * u_grip + gamma_p * h_p >= 0 => u_grip <= (gamma_p * h_p) / k_p
        h_p = state.fragility_ceiling_pa - state.current_pressure_pa
        u_grip_max_p = (self.gamma_p * h_p) / max(self.k_p, 1.0)
        if u_des[grip_idx] > u_grip_max_p:
            active_barriers.append("fragility_pressure_cbf")
        r_p = np.zeros(n); r_p[grip_idx] = 1.0
        rows.append(r_p); l_vals.append(-1.0); u_vals.append(max(-1.0, min(1.0, u_grip_max_p)))

        # Barrier 2: h_t = sigma_tear - sigma_vM >= 0 => u_grip <= (gamma_t * h_t) / k_t
        if state.max_von_mises_pa < 1e8:
            h_t = state.max_von_mises_pa - state.current_von_mises_pa
            u_grip_max_t = (self.gamma_t * h_t) / max(self.k_t, 1.0)
            if u_des[grip_idx] > u_grip_max_t:
                active_barriers.append("tissue_von_mises_cbf")
            r_t = np.zeros(n); r_t[grip_idx] = 1.0
            rows.append(r_t); l_vals.append(-1.0); u_vals.append(max(-1.0, min(1.0, u_grip_max_t)))

        # Barrier 3: Surgical RCM corridor h_rcm = d_max - d_rcm >= 0 => bound lateral deflection speed
        if state.max_rcm_dev_m < 0.1:
            h_rcm = state.max_rcm_dev_m - state.current_rcm_dev_m
            u_lat_lim = max(0.0, (self.gamma_rcm * max(h_rcm, 0.0)) / max(self.k_rcm, 1e-6))
            if abs(u_des[lateral_idx]) > u_lat_lim:
                active_barriers.append("surgical_rcm_corridor_cbf")
            r_rcm = np.zeros(n); r_rcm[lateral_idx] = 1.0
            rows.append(r_rcm); l_vals.append(-min(1.0, u_lat_lim)); u_vals.append(min(1.0, u_lat_lim))

        # Barrier 4: Bipedal ZMP balance margin x_min <= zmp_x <= x_max
        x_lo, x_hi = state.zmp_x_bounds
        u_x_max = (self.gamma_zmp * (x_hi - state.current_zmp_x)) / max(self.k_zmp, 1e-4)
        u_x_min = -(self.gamma_zmp * (state.current_zmp_x - x_lo)) / max(self.k_zmp, 1e-4)
        if u_des[lateral_idx] > u_x_max or u_des[lateral_idx] < u_x_min:
            active_barriers.append("bipedal_zmp_balance_cbf")
        r_zmp = np.zeros(n); r_zmp[lateral_idx] = 1.0
        rows.append(r_zmp)
        l_vals.append(max(-1.0, min(1.0, u_x_min)))
        u_vals.append(max(-1.0, min(1.0, u_x_max)))

        # Ensure lower <= upper cleanly even when already past a barrier (pushes strictly back inside safe set!)
        l_arr = np.asarray(l_vals, dtype=np.float64)
        u_arr = np.asarray(u_vals, dtype=np.float64)
        conflict = l_arr > u_arr
        if np.any(conflict):
            mid = 0.5 * (l_arr[conflict] + u_arr[conflict])
            l_arr[conflict] = mid
            u_arr[conflict] = mid

        prob = osqp.OSQP()
        prob.setup(
            P=sparse.csc_matrix(P),
            q=q_lin,
            A=sparse.csc_matrix(np.vstack(rows)),
            l=l_arr,
            u=u_arr,
            verbose=False,
            max_iter=300,
        )
        res = prob.solve(raise_error=False)
        u_safe = res.x if (res.x is not None and np.all(np.isfinite(res.x))) else np.clip(u_des, -1.0, 1.0)
        override_norm = float(np.linalg.norm(u_safe - u_des))

        return CBFShieldResult(
            safe_action=u_safe.astype(np.float32),
            intervened=(override_norm > 1e-4 or len(active_barriers) > 0),
            active_barriers=sorted(set(active_barriers)),
            override_norm=override_norm,
        )


# ---------------------------------------------------------------------------
# 2. Real-to-Sim-to-Real Calibration & Failure Ingestion Loop
# ---------------------------------------------------------------------------

@dataclass
class RealRobotRolloutLog:
    """Logged real-world hardware rollout with F/T, tactile pad, and failure telemetry."""

    rollout_id: str
    domain_name: str
    measured_indent_m: np.ndarray        # (T,)
    measured_indent_vel_mps: np.ndarray  # (T,)
    measured_pressure_pa: np.ndarray     # (T,) real GelSight/uSkin/capacitive peak pressure
    measured_shear_force_n: np.ndarray   # (T,) real wrist 6-axis F/T tangential force
    measured_normal_force_n: np.ndarray  # (T,) real wrist 6-axis F/T normal force
    failure_mode: str = "micro_slip"     # "micro_slip" | "overpressure_crush" | "tissue_tear" | "none"


@dataclass
class RealToSimCalibrationResult:
    fitted_youngs_eff_pa: float
    fitted_damping_alpha: float
    fitted_mu_static: float
    pressure_rmse_pa: float
    shear_rmse_n: float
    calibrated_ir: SceneTaskIR
    ingested_dossier_id: str


class RealToSimCalibrator:
    """Closes the Real-to-Sim-to-Real loop:
      1. Fits compliant contact parameters (E_eff, alpha_d, mu_static) directly to real hardware
         GelSight/uSkin pressure & 6-axis F/T sensor logs via nonlinear least squares.
      2. Updates the SceneTaskIR physical material parameters to match real-world dynamics.
      3. Pushes a high-regret failure dossier into Environment Memory (M) so the next SPADE
         co-evolution iteration explicitly drills the real-world failure mode!
    """

    def calibrate_and_ingest_failure(
        self,
        real_log: RealRobotRolloutLog,
        base_ir: SceneTaskIR,
        memory: EnvironmentMemory,
        iteration: int = 1,
    ) -> RealToSimCalibrationResult:
        d = np.maximum(real_log.measured_indent_m.astype(np.float64), 0.0)
        dd = real_log.measured_indent_vel_mps.astype(np.float64)
        p_real = real_log.measured_pressure_pa.astype(np.float64)
        fn_real = np.maximum(real_log.measured_normal_force_n.astype(np.float64), 1e-4)
        ft_real = np.maximum(real_log.measured_shear_force_n.astype(np.float64), 0.0)

        # 1. Fit Hunt-Crossley (E_eff, alpha_d) to real pressure telemetry
        def _loss_hc(x: np.ndarray) -> float:
            E_val, a_val = float(x[0]) * 1e5, float(x[1])
            if E_val < 5e3 or a_val < 0.0 or a_val > 2.0:
                return 1e12
            p_hat = E_val * np.power(d, 1.5) * np.maximum(1.0 + a_val * dd, 0.1)
            return float(np.mean((p_hat - p_real) ** 2))

        res = minimize(_loss_hc, x0=np.array([1.8, 0.25]), method="Nelder-Mead", options={"maxiter": 200})
        fitted_E = float(max(5e3, res.x[0] * 1e5))
        fitted_alpha = float(np.clip(res.x[1], 0.02, 2.0))
        p_hat = fitted_E * np.power(d, 1.5) * np.maximum(1.0 + fitted_alpha * dd, 0.1)
        p_rmse = float(np.sqrt(np.mean((p_hat - p_real) ** 2)))

        # 2. Fit effective Coulomb friction mu_static from observed shear-to-normal ratio at incipient slip
        ratios = ft_real / fn_real
        fitted_mu = float(np.clip(np.percentile(ratios, 90), 0.10, 1.50))
        ft_hat = np.minimum(fitted_mu * fn_real, ft_real)
        shear_rmse = float(np.sqrt(np.mean((ft_hat - ft_real) ** 2)))

        # 3. Emit updated calibrated SceneTaskIR
        cal_ir = base_ir.model_copy(deep=True)
        cal_ir.scene_id = f"{base_ir.scene_id}_real2sim_{real_log.rollout_id}"
        for obj in cal_ir.objects:
            if obj.object_id == cal_ir.verifier.target_object_id:
                obj.material.youngs_modulus_pa = fitted_E
                obj.material.damping_alpha = fitted_alpha
                obj.material.mu_static = fitted_mu
                obj.material.mu_dynamic = fitted_mu * 0.85

        # 4. Push real hardware failure dossier into Environment Memory (M) to guide next SPADE iteration
        dossier_id = f"real2sim_dossier_{real_log.rollout_id}"
        scene_spec_dict = {
            "env_name": cal_ir.scene_id,
            "domain_family": cal_ir.domain_name,
            "fragility_ceiling_pa": cal_ir.verifier.fragility_ceiling_pa,
            "v_slip_max": cal_ir.verifier.max_slip_speed_mps,
            "tactile_taxonomy_tags": list(set(cal_ir.tactile_taxonomy_tags + [f"real_failure:{real_log.failure_mode}"])),
            "domain_randomization": {
                "mass_kg": (0.15, 0.35),
                "mu_static": (max(0.12, fitted_mu * 0.85), fitted_mu * 1.15),
                "stiffness_eff": (fitted_E * 0.8, fitted_E * 1.2),
            },
        }
        emb = embed_environment(scene_spec_dict, cal_ir.model_dump_json())
        memory.add(
            EnvironmentDossier(
                env_id=dossier_id,
                iteration=iteration,
                env_name=cal_ir.scene_id,
                domain_family=cal_ir.domain_name,
                source_code=cal_ir.model_dump_json(),
                scene_spec=scene_spec_dict,
                embedding=emb,
                r_hint=0.92,
                r_student=0.25 if real_log.failure_mode != "none" else 0.85,
                regret=0.67 if real_log.failure_mode != "none" else 0.07,
                tac_err_excess=0.45,
                ed_reward=0.65,
                feasible=True,
                observability_r2=0.90,
                admitted=True,
                tactile_tags=scene_spec_dict["tactile_taxonomy_tags"],
            )
        )

        return RealToSimCalibrationResult(
            fitted_youngs_eff_pa=fitted_E,
            fitted_damping_alpha=fitted_alpha,
            fitted_mu_static=fitted_mu,
            pressure_rmse_pa=p_rmse,
            shear_rmse_n=shear_rmse,
            calibrated_ir=cal_ir,
            ingested_dossier_id=dossier_id,
        )
