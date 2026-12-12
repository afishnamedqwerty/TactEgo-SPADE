"""Stage 4: Tactile-Native SPADE Closed-Loop Co-Evolution."""

from tactile_spade.stage4.anti_hacking import (
    FullAntiHackingReport,
    HintAblationCeilingValidator,
    ObservabilityAuditResult,
    StaticASTAuditor,
    StaticAuditResult,
    SystemIDObservabilityProbe,
    run_four_layer_anti_hacking_audit,
)
from tactile_spade.stage4.canonical_envs import (
    CANONICAL_BENCHMARK_ENVS,
    ArticulatedDetentEnv,
    BlindInHandReorientationEnv,
    DeformableComplianceEnv,
    FragilePinchEnv,
    LowMuShearLiftEnv,
)
from tactile_spade.stage4.designer import (
    CandidateEnvSpec,
    ScreenedEnvOutcome,
    TactileEnvironmentDesigner,
    compile_sandboxed_env_class,
    evaluate_policy_on_env,
)
from tactile_spade.stage4.env_contract import (
    BaseTactileSPADEEnv,
    PrivilegedHint,
    TactileGroundTruth,
    TactileSPADEEnv,
)
from tactile_spade.stage4.memory import EnvironmentDossier, EnvironmentMemory, embed_environment
from tactile_spade.stage4.orchestrator import SPADEIterationReport, TactileSPADEOrchestrator
from tactile_spade.stage4.policies import (
    DenseTactilePredictionHeads,
    PolicyOutput,
    PrivilegedHintedPolicy,
    TactileStudentPolicy,
)

__all__ = [
    "TactileGroundTruth",
    "PrivilegedHint",
    "TactileSPADEEnv",
    "BaseTactileSPADEEnv",
    "CANONICAL_BENCHMARK_ENVS",
    "FragilePinchEnv",
    "LowMuShearLiftEnv",
    "BlindInHandReorientationEnv",
    "ArticulatedDetentEnv",
    "DeformableComplianceEnv",
    "StaticASTAuditor",
    "StaticAuditResult",
    "HintAblationCeilingValidator",
    "SystemIDObservabilityProbe",
    "ObservabilityAuditResult",
    "FullAntiHackingReport",
    "run_four_layer_anti_hacking_audit",
    "DenseTactilePredictionHeads",
    "PolicyOutput",
    "PrivilegedHintedPolicy",
    "TactileStudentPolicy",
    "EnvironmentDossier",
    "EnvironmentMemory",
    "embed_environment",
    "CandidateEnvSpec",
    "ScreenedEnvOutcome",
    "TactileEnvironmentDesigner",
    "compile_sandboxed_env_class",
    "evaluate_policy_on_env",
    "SPADEIterationReport",
    "TactileSPADEOrchestrator",
]
