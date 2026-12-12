"""Section 8 & 9 Evaluation Suite, Benchmarks, Roadmap Gates, and Telemetry Dashboard."""

from tactile_spade.eval.benchmarks import (
    PhasedRoadmapGateEvaluator,
    PhaseGateStatus,
    PhysicalSafetyDexterityKPIs,
    StaticDRComparisonResult,
    VisualTactileGapKPIs,
    evaluate_physical_safety_and_dexterity,
    evaluate_spade_vs_static_dr,
    evaluate_tactile_fidelity_suite,
    evaluate_visual_tactile_policy_gap,
)
from tactile_spade.eval.dashboard import TelemetryDashboard
from tactile_spade.eval.metrics import (
    TactileEstimationFidelityKPIs,
    compute_tactile_estimation_fidelity,
)

__all__ = [
    "TactileEstimationFidelityKPIs",
    "compute_tactile_estimation_fidelity",
    "PhysicalSafetyDexterityKPIs",
    "VisualTactileGapKPIs",
    "StaticDRComparisonResult",
    "PhaseGateStatus",
    "PhasedRoadmapGateEvaluator",
    "evaluate_tactile_fidelity_suite",
    "evaluate_visual_tactile_policy_gap",
    "evaluate_physical_safety_and_dexterity",
    "evaluate_spade_vs_static_dr",
    "TelemetryDashboard",
]
