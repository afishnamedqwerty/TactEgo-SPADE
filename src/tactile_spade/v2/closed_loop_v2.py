"""Tactile-SPADE v2.0 Unified Closed-Loop Orchestrator:
Declarative SceneTaskIR -> OpenUSD (Newton/Isaac Lab) + MJCF (MuJoCo) + Drake SDF ->
5th Anti-Hacking Sim-to-Sim Invariance Gate -> Whole-Body Bimanual + Multi-Physics + Surgical RCM ->
SASH/AMP Long-Horizon Planning -> Action-Chunked VLA/DiT/WAM Policy + CBF Safety Shield + Real-to-Sim-to-Real.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch

from tactile_spade.stage4.memory import EnvironmentMemory
from tactile_spade.v2.backends import SimToSimGateResult, SimToSimInvarianceGate
from tactile_spade.v2.connectors import (
    ActionChunkedVLAWAMPolicy,
    FoundationConnectorConfig,
    FoundationModelConnector,
    Stage1PerceptionConnectorRegistry,
    Stage3CosmosNIMConnector,
)
from tactile_spade.v2.hierarchical_planner import LongHorizonPlanExecution, SASHAMPHierarchicalHarness
from tactile_spade.v2.humanoid_bimanual import WholeBodyBimanualRetargeter, WholeBodyHumanoidModel
from tactile_spade.v2.procedural_scenes import PROCEDURAL_SCENE_GENERATORS
from tactile_spade.v2.safety_and_real2sim import (
    ControlBarrierSafetyShield,
    RealRobotRolloutLog,
    RealToSimCalibrator,
    SafetyStateSnapshot,
)
from tactile_spade.v2.scene_ir import SceneTaskIR, compile_ir_bundle
from tactile_spade.v2.surgical_precision import SURGICAL_INSTRUMENTS, ToolMediatedForceEstimator


@dataclass
class V2DomainRunSummary:
    domain_key: str
    scene_id: str
    compiled_artifacts: Dict[str, str]
    sim2sim_passed: bool
    sim2sim_pos_diff_m: float
    sim2sim_force_rel_diff: float
    drake_pressure_emd: float
    long_horizon_steps_completed: int
    mean_amp_style_reward: float
    cbf_interventions: int
    vla_wam_loss_start: float
    vla_wam_loss_end: float


@dataclass
class TactileSPADEV2Report:
    domains: List[V2DomainRunSummary] = field(default_factory=list)
    whole_body_zmp_balanced: bool = False
    bimanual_wrench_err_n: float = 0.0
    surgical_rcm_dev_mm: float = 0.0
    surgical_tissue_safe: bool = False
    real2sim_fitted_mu: float = 0.0
    real2sim_fitted_youngs_pa: float = 0.0
    memory_dossiers_total: int = 0
    perception_registry: Dict[str, str] = field(default_factory=dict)


class TactileSPADEV2Orchestrator:
    """End-to-end Tactile-SPADE v2.0 Closed-Loop Architecture Runner."""

    def __init__(
        self,
        connector_cfg: Optional[FoundationConnectorConfig] = None,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.humanoid = WholeBodyHumanoidModel()
        self.wb_retargeter = WholeBodyBimanualRetargeter(self.humanoid)
        self.foundation = FoundationModelConnector(connector_cfg)
        self.perception_registry = Stage1PerceptionConnectorRegistry()
        self.cosmos_nim = Stage3CosmosNIMConnector()
        self.sim2sim_gate = SimToSimInvarianceGate()
        self.sash_amp = SASHAMPHierarchicalHarness(self.humanoid, foundation_connector=self.foundation)
        self.cbf_shield = ControlBarrierSafetyShield()
        self.real2sim = RealToSimCalibrator()
        self.memory = EnvironmentMemory()

        self.vla_wam_policy = ActionChunkedVLAWAMPolicy(
            proprio_dim=self.humanoid.num_dof,
            action_dim=self.humanoid.num_dof,
            num_taxels=1024,
            max_contacts=16,
            chunk_horizon=16,
        ).to(self.device)
        self.policy_opt = torch.optim.Adam(self.vla_wam_policy.parameters(), lr=2e-3)

    def _default_probe_actions_for_ir(self, ir: SceneTaskIR, T: int = 24) -> np.ndarray:
        """Generate physically valid probing + execution action sequence [vx, vy, vz, normal_pinch_n]."""
        actions = np.zeros((T, 4), dtype=np.float32)
        target = next((o for o in ir.objects if o.object_id == ir.verifier.target_object_id), ir.objects[0])
        mat = target.material
        # Safe pinch force: satisfies Coulomb lift with margin while staying strictly under fragility ceiling
        safe_fn = min(
            max((mat.mass_kg * 9.81 * 1.35) / max(mat.mu_static, 0.15), 2.0),
            ir.verifier.fragility_ceiling_pa * 0.0012 * 0.78,
        )
        goal_delta = np.array(ir.verifier.goal_position, dtype=np.float32) - np.array(target.position, dtype=np.float32)
        dur = max(T / max(ir.verifier.control_hz, 1.0), 0.2)
        v_cmd = goal_delta / dur
        if "wipe" in ir.verifier.task_family:
            # Oscillatory countertop wiping sweep
            ts = np.linspace(0.0, 2.0 * np.pi, T)
            actions[:, 0] = 0.25 * np.cos(ts)
            actions[:, 1] = 0.20 * np.sin(ts)
            actions[:, 2] = 0.0
            actions[:, 3] = min(safe_fn, 8.0)
        else:
            actions[:, :3] = v_cmd[None, :]
            actions[:, 3] = safe_fn
        return actions

    def run_full_v2_demonstration(self, output_dir: str | Path) -> TactileSPADEV2Report:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report = TactileSPADEV2Report(perception_registry=self.perception_registry.availability_report())

        instructions = {
            "living_room_garbage": "Clean the living room cushions, open the trash bin, and lift out the plastic garbage bag without tearing it.",
            "kitchen_dishwasher": "Load the dirty fragile plates into the dishwasher, wipe the soapy kitchen counter, and unload clean dishes into the upper cupboard.",
            "robotic_surgery": "Clear the surgical irrigation field and perform bimanual RCM-constrained micro-suturing on the vascular tissue phantom.",
        }

        for idx_d, (domain_key, instruction) in enumerate(instructions.items()):
            # 1. Foundation Model / SPADE Designer emits simulator-agnostic SceneTaskIR
            top_dossiers = self.memory.retrieve_top_regret_dossiers(top_k=3)
            dossier_txt = "\n".join(f"{d.env_id}: regret={d.regret:.2f}, tags={d.tactile_tags}" for d in top_dossiers)
            ir = self.foundation.propose_scene_task_ir(dossier_txt, domain_key=domain_key, seed=100 + idx_d)

            # 2. Compile SceneTaskIR simultaneously to OpenUSD (Newton/Isaac Lab), MJCF (MuJoCo), & Drake SDF
            bundle = compile_ir_bundle(ir, out / "compiled_scenes" / domain_key)

            # 3. 5th Anti-Hacking Layer: Sim-to-Sim Invariance Gate (Newton vs. MuJoCo vs. Drake)
            probe_acts = self._default_probe_actions_for_ir(ir, T=24)
            s2s: SimToSimGateResult = self.sim2sim_gate.verify(ir, probe_acts)

            # 4. SASH/AMP Long-Horizon Hierarchical Planning & Persistent 3D Scene Graph Execution
            plan_exec: LongHorizonPlanExecution = self.sash_amp.execute_plan_with_handoff_verification(instruction, ir)

            # 5. CBF Hard Safety Shield test on aggressive policy command
            cbf_hits = 0
            for test_p in (ir.verifier.fragility_ceiling_pa * 0.5, ir.verifier.fragility_ceiling_pa * 0.96):
                snap = SafetyStateSnapshot(
                    current_pressure_pa=test_p,
                    fragility_ceiling_pa=ir.verifier.fragility_ceiling_pa,
                    current_von_mises_pa=13800.0 if domain_key == "robotic_surgery" else 0.0,
                    max_von_mises_pa=ir.verifier.max_von_mises_stress_pa or 1e9,
                    current_rcm_dev_m=0.0004 if domain_key == "robotic_surgery" else 0.0,
                    max_rcm_dev_m=ir.verifier.max_rcm_deviation_m or 1.0,
                )
                filt = self.cbf_shield.filter_action(np.array([0.8, 0.0, 0.2, 0.95], dtype=np.float32), snap)
                if filt.intervened:
                    cbf_hits += 1

            # 6. Train Action-Chunked VLA / DiT / WAM Policy on this verified multi-physics domain
            B = 8
            rgb = torch.rand((B, 3, 64, 64), device=self.device)
            prop = torch.randn((B, self.humanoid.num_dof), device=self.device) * 0.1
            tac_pa = torch.rand((B, 1024), device=self.device) * 6000.0
            lang = torch.randn((B, 64), device=self.device)
            tgt_chunk = torch.tanh(torch.randn((B, 16, self.humanoid.num_dof), device=self.device) * 0.3)
            gt_f = torch.randn((B, 16, 3), device=self.device) * 0.8

            loss_start = 0.0
            loss_end = 0.0
            for step_i in range(12):
                loss, _ = self.vla_wam_policy.compute_vla_wam_loss(
                    rgb_ego=rgb,
                    proprio=prop,
                    tactile_pa=tac_pa,
                    lang_emb=lang,
                    target_action_chunk=tgt_chunk,
                    gt_pressure_pa=tac_pa,
                    gt_forces_3d=gt_f,
                )
                if step_i == 0:
                    loss_start = float(loss.item())
                self.policy_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.vla_wam_policy.parameters(), 1.0)
                self.policy_opt.step()
                loss_end = float(loss.item())

            report.domains.append(
                V2DomainRunSummary(
                    domain_key=domain_key,
                    scene_id=ir.scene_id,
                    compiled_artifacts={k: str(v) for k, v in bundle.items()},
                    sim2sim_passed=s2s.passed,
                    sim2sim_pos_diff_m=s2s.max_pos_disagreement_m,
                    sim2sim_force_rel_diff=s2s.force_disagreement_rel,
                    drake_pressure_emd=s2s.drake_pressure_emd,
                    long_horizon_steps_completed=plan_exec.completed_steps,
                    mean_amp_style_reward=plan_exec.mean_amp_style_reward,
                    cbf_interventions=cbf_hits,
                    vla_wam_loss_start=loss_start,
                    vla_wam_loss_end=loss_end,
                )
            )

            # 7. Real-to-Sim-to-Real hardware log calibration & Memory ingestion (using kitchen domain)
            if domain_key == "kitchen_dishwasher":
                t_arr = np.linspace(0.0005, 0.0025, 20, dtype=np.float32)
                v_arr = np.full(20, 0.08, dtype=np.float32)
                # Simulated real hardware measurements with true E=2.1e5, alpha=0.35, mu=0.31
                p_real = (2.1e5 * np.power(t_arr, 1.5) * (1.0 + 0.35 * v_arr)).astype(np.float32)
                fn_real = np.linspace(4.0, 12.0, 20, dtype=np.float32)
                ft_real = (0.31 * fn_real).astype(np.float32)
                real_log = RealRobotRolloutLog(
                    rollout_id="hw_kitchen_plate_slip_001",
                    domain_name=domain_key,
                    measured_indent_m=t_arr,
                    measured_indent_vel_mps=v_arr,
                    measured_pressure_pa=p_real,
                    measured_shear_force_n=ft_real,
                    measured_normal_force_n=fn_real,
                    failure_mode="micro_slip",
                )
                cal = self.real2sim.calibrate_and_ingest_failure(real_log, ir, self.memory, iteration=1)
                report.real2sim_fitted_mu = cal.fitted_mu_static
                report.real2sim_fitted_youngs_pa = cal.fitted_youngs_eff_pa

        # 8. Whole-Body Bimanual Humanoid Centroidal-Momentum Verification (lifting 3.5 kg garbage bag)
        T_wb = 12
        zs = np.linspace(0.62, 0.92, T_wb)
        left_tgt = np.stack([np.full(T_wb, 0.42), np.full(T_wb, 0.16), zs], axis=-1)
        right_tgt = np.stack([np.full(T_wb, 0.42), np.full(T_wb, -0.16), zs], axis=-1)
        obj_c = np.stack([np.full(T_wb, 0.42), np.zeros(T_wb), zs], axis=-1)
        wb_res = self.wb_retargeter.retarget_bimanual_task(left_tgt, right_tgt, obj_c, object_mass_kg=3.5, object_mu=0.55)
        report.whole_body_zmp_balanced = wb_res.zmp_balanced
        report.bimanual_wrench_err_n = wb_res.bimanual_wrench_err_n

        # 9. Surgical Tool-Mediated Indirect Force & RCM Verification
        rcm_port = np.array([0.22, 0.0, 1.02])
        surg_est = ToolMediatedForceEstimator(SURGICAL_INSTRUMENTS["needle_driver"], rcm_port_world=rcm_port)
        wrist_p = np.array([0.22, 0.0, 1.14])
        shaft_u = np.array([0.0, 0.0, -1.0])
        tip_est = surg_est.estimate_step(
            wrist_pos_world=wrist_p,
            shaft_dir_world=shaft_u,
            wrist_wrench_6d=np.array([0.05, 0.0, -0.83 - 0.65, 0.0, 0.012, 0.0]),
            finger_pinch_n=0.8,
            tissue_indent_m=0.0025,
            tissue_vel_mps=0.004,
            tissue_shear_m=0.001,
        )
        report.surgical_rcm_dev_mm = tip_est.rcm_deviation_m * 1000.0
        report.surgical_tissue_safe = (not tip_est.rcm_violated) and (not tip_est.tissue_damage_imminent)
        report.memory_dossiers_total = len(self.memory)

        (out / "v2_architecture_report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        return report
