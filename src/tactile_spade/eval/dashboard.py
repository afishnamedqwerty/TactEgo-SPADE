"""Section 8 & 9: Complete 5-Group Telemetry Dashboard & Phased Quantitative Exit-Gate Reporter."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from tactile_spade.eval.benchmarks import (
    PhaseGateStatus,
    PhysicalSafetyDexterityKPIs,
    StaticDRComparisonResult,
    VisualTactileGapKPIs,
)
from tactile_spade.eval.metrics import TactileEstimationFidelityKPIs
from tactile_spade.stage4.orchestrator import SPADEIterationReport


@dataclass
class TelemetryDashboard:
    """Aggregates ALL 5 Section 9 KPI groups + Section 8 Phased Roadmap Exit Gates (Phases 0-4)."""

    ingestion_yield: Dict[str, float] = field(default_factory=dict)
    retargeting_yield: Dict[str, float] = field(default_factory=dict)
    calibration_kpis: Dict[str, float] = field(default_factory=dict)
    tactile_fidelity: Dict[str, float] = field(default_factory=dict)
    spade_iterations: List[Dict[str, Any]] = field(default_factory=list)
    cosmos_alignment: Dict[str, float] = field(default_factory=dict)
    safety_dexterity: Dict[str, float] = field(default_factory=dict)
    static_dr_comparison: Dict[str, Any] = field(default_factory=dict)
    roadmap_gates: List[Dict[str, Any]] = field(default_factory=list)

    def record_stage1(self, summary: Dict[str, float]) -> None:
        self.ingestion_yield.update(summary)

    def record_stage2(self, summary: Dict[str, float]) -> None:
        self.retargeting_yield.update(summary)

    def record_calibration(self, mean_emd: float, passed: bool, steps_per_sec: Optional[float] = None) -> None:
        self.calibration_kpis["hydroelastic_emd"] = float(mean_emd)
        self.calibration_kpis["hydroelastic_passed"] = 1.0 if passed else 0.0
        if steps_per_sec is not None:
            self.calibration_kpis["sim_steps_per_sec"] = float(steps_per_sec)

    def record_tactile_fidelity(self, kpis: TactileEstimationFidelityKPIs, rel_force_mae_pct: float = 0.0) -> None:
        self.tactile_fidelity = asdict(kpis)
        self.tactile_fidelity["rel_force_mae_pct"] = float(rel_force_mae_pct)

    def record_stage3(
        self,
        summary: Dict[str, float],
        policy_gap: Optional[VisualTactileGapKPIs] = None,
    ) -> None:
        self.cosmos_alignment.update(summary)
        if policy_gap is not None:
            self.cosmos_alignment.update(asdict(policy_gap))

    def record_spade_iterations(self, reports: List[SPADEIterationReport]) -> None:
        self.spade_iterations = [asdict(r) for r in reports]

    def record_safety_dexterity(self, kpis: PhysicalSafetyDexterityKPIs) -> None:
        self.safety_dexterity = asdict(kpis)

    def record_static_dr_comparison(self, comp: StaticDRComparisonResult) -> None:
        self.static_dr_comparison = asdict(comp)

    def record_roadmap_gates(self, gates: List[PhaseGateStatus]) -> None:
        self.roadmap_gates = [asdict(g) for g in gates]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kpi_1_ingestion_retargeting_yield": {
                "stage1": self.ingestion_yield,
                "stage2": self.retargeting_yield,
                "phase0_calibration": self.calibration_kpis,
            },
            "kpi_2_tactile_estimation_fidelity": self.tactile_fidelity,
            "kpi_3_spade_curriculum_health": self.spade_iterations,
            "kpi_4_visual_tactile_alignment": self.cosmos_alignment,
            "kpi_5_physical_safety_dexterity": self.safety_dexterity,
            "static_dr_comparison": self.static_dr_comparison,
            "section8_phased_roadmap_gates": self.roadmap_gates,
        }

    def export_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    def render_markdown(self) -> str:
        tf = self.tactile_fidelity
        sd = self.safety_dexterity
        ca = self.cosmos_alignment
        lines = [
            "# Tactile-SPADE Telemetry Dashboard (Section 8 & 9)",
            "",
            "## KPI 1: Ingestion, Retargeting & Calibration Yield",
            f"- Stage 1 Pass Rate: `{self.ingestion_yield.get('pass_rate', 0.0):.1%}` | Mean Reproj Err: `{self.ingestion_yield.get('mean_reproj_err_px', 0.0):.2f} px`",
            f"- Stage 2 Admission Rate: `{self.retargeting_yield.get('admission_rate', 0.0):.1%}` | Mean SQP Latency: `{self.retargeting_yield.get('mean_sqp_ms', 0.0):.2f} ms/frame` | Mean Pos Err: `{self.retargeting_yield.get('mean_pos_err_m', 0.0)*100:.2f} cm`",
            f"- Phase 0 Calibration EMD: `{self.calibration_kpis.get('hydroelastic_emd', 0.0):.4f}` (Gate <= 0.08) | GPU Throughput: `{self.calibration_kpis.get('sim_steps_per_sec', 0.0):,.0f} steps/s`",
            "",
            "## KPI 2: Tactile Estimation Fidelity (5 Held-Out Tactile Domains)",
            f"- Hand Pose: MPJPE `{tf.get('mpjpe_mm', 0.0):.2f} mm` | Joint Angle MAE `{tf.get('joint_angle_mae_deg', 0.0):.2f} deg`",
            f"- Pressure Map: Pearson r `{tf.get('taxel_pearson_r', 0.0):.3f}` | EMD `{tf.get('pressure_emd', 0.0):.4f}` | Peak MAE `{tf.get('peak_pressure_mae_kpa', 0.0):.2f} kPa`",
            f"- 3D Contact: F1 `{tf.get('contact_f1', 0.0):.3f}` | IoU `{tf.get('contact_iou', 0.0):.3f}` | Chamfer `{tf.get('chamfer_dist_mm', 0.0):.2f} mm`",
            f"- 3D Force & Wrench: Mag MAE `{tf.get('force_mag_mae_n', 0.0):.3f} N` (`{tf.get('rel_force_mae_pct', 0.0):.1f}%`) | Angle Err `{tf.get('force_angle_err_deg', 0.0):.2f} deg` | Net Wrench Err `{tf.get('net_wrench_force_err_n', 0.0):.3f} N`",
            "",
            "## KPI 3: SPADE Curriculum Health & Closed-Loop Co-Evolution",
            "| Iter | Compile % | Feas % | Obs Rej % | Regret | Diversity H | Student Loss | Bench Succ % | Bench Force MAE (N) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.spade_iterations:
            lines.append(
                f"| {r['iteration']} | {r['compile_pass_rate']*100:.0f}% | {r['feasibility_pass_rate']*100:.0f}% | "
                f"{r['observability_rejection_rate']*100:.0f}% | {r['mean_regret']:.3f} | {r['memory_diversity_entropy']:.2f} | "
                f"{r['student_loss']:.3f} | {r['mean_benchmark_success']*100:.1f}% | {r['mean_benchmark_force_mae']:.3f} |"
            )

        lines.extend(
            [
                "",
                "## KPI 4: Visual-Tactile Alignment Health (Stage 3 Cosmos)",
                f"- Audit Pass Rate: `{ca.get('audit_pass_rate', 0.0):.1%}` | Mask IoU: `{ca.get('mean_mask_iou', 0.0):.3f}` | Optical Flow: `{ca.get('mean_optical_flow', 0.0):.3f}` | Cosmos-Reason2: `{ca.get('mean_cosmos_reason', 0.0):.3f}`",
                f"- Sim-RGB vs. Cosmos-RGB Policy Gap: Action L1 `{ca.get('clean_sim_vs_cosmos_action_l1_gap', 0.0):.4f}` | Force MAE Gap `{ca.get('clean_sim_vs_cosmos_force_mae_gap_n', 0.0):.4f} N`",
                "",
                "## KPI 5: Physical Safety & Dexterity Metrics (External Shear Perturbation)",
                f"- Held-Out Task Success: `{sd.get('heldout_task_success_rate', 0.0):.1%}` | Fragility Overpressure Violations: `{sd.get('fragility_overpressure_viol_rate', 0.0):.1%}`",
                f"- Unplanned Slip/Drop Rate: `{sd.get('unplanned_slip_drop_rate', 0.0):.1%}` | Micro-Slip Recovery Rate: `{sd.get('micro_slip_recovery_rate', 0.0):.1%}`",
            ]
        )

        if self.static_dr_comparison:
            sc = self.static_dr_comparison
            lines.extend(
                [
                    "",
                    "## SPADE vs. Static Domain Randomization (5 Held-Out Domains)",
                    f"- Tactile-SPADE: `{sc['spade_mean_success']:.1%}` vs. Static DR: `{sc['static_dr_mean_success']:.1%}` (Gain: `{sc['absolute_gain']:+.1%}`)",
                ]
            )

        if self.roadmap_gates:
            lines.extend(["", "## Section 8 Phased Engineering Roadmap Exit Gates"])
            for g in self.roadmap_gates:
                status = "PASS" if g["passed"] else "PENDING"
                lines.append(f"- [{status}] **{g['phase']}** — {g['criteria']}")

        return "\n".join(lines) + "\n"
