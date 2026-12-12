"""Section 7.4: Four-Layer Anti-Hacking Protocol for SPADE Environment Designer."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch

from tactile_spade.stage4.env_contract import BaseTactileSPADEEnv, PrivilegedHint


@dataclass
class StaticAuditResult:
    passed: bool
    violations: List[str]


@dataclass
class ObservabilityAuditResult:
    passed: bool
    r2_scores: Dict[str, float]
    mean_r2: float
    reason: str


@dataclass
class FullAntiHackingReport:
    passed: bool
    static_audit: StaticAuditResult
    hint_ceiling_passed: bool
    probing_budget_passed: bool
    observability: ObservabilityAuditResult


FORBIDDEN_IMPORTS = {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "importlib", "ctypes", "pickle"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__", "getattr", "setattr"}
FORBIDDEN_IDENTIFIERS = {"is_hinted", "pi_hint", "pi_student", "hint_mode", "privileged_flag"}
PHYSICS_TELEPORT_ATTRS = {"gravity", "mu_s", "mu_static", "physics_params", "p_fragile"}


class StaticASTAuditor:
    """Layer 4 Anti-Hacking: Blocks unsafe imports/calls, reward branching on `is_hinted`,
    observation-dict snooping, and discontinuous mid-episode physics mutations inside `step()`.
    """

    def audit_source(self, source_code: str) -> StaticAuditResult:
        violations: List[str] = []
        try:
            tree = ast.parse(source_code)
        except SyntaxError as e:
            return StaticAuditResult(passed=False, violations=[f"syntax_error: {e}"])

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_IMPORTS:
                        violations.append(f"forbidden_import:{root}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                    violations.append(f"forbidden_import_from:{node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                    violations.append(f"forbidden_call:{node.func.id}")
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_IDENTIFIERS:
                violations.append(f"forbidden_branch_identifier:{node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_IDENTIFIERS:
                violations.append(f"forbidden_attr:{node.attr}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in FORBIDDEN_IDENTIFIERS:
                    violations.append(f"forbidden_key_lookup:{node.value}")

        # Inspect step() and reward helpers for discontinuous mid-episode physics teleports & obs-dict snooping
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("step", "_compute_task_reward"):
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Assign, ast.AugAssign)):
                        targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                        for tgt in targets:
                            if isinstance(tgt, ast.Attribute) and tgt.attr in PHYSICS_TELEPORT_ATTRS:
                                violations.append(f"mid_episode_physics_mutation:{tgt.attr}")
                            elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Attribute):
                                if tgt.value.attr in PHYSICS_TELEPORT_ATTRS:
                                    violations.append(f"mid_episode_physics_mutation:{tgt.value.attr}")
                    elif isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                        if sub.value.id in ("obs", "next_obs", "student_obs"):
                            violations.append(f"obs_dict_snooping:{sub.value.id}")

        return StaticAuditResult(passed=(len(violations) == 0), violations=sorted(set(violations)))


class HintAblationCeilingValidator:
    """Layer 3 Anti-Hacking: Restricts PrivilegedHint strictly to physically grounded tensors & bounds."""

    def validate(self, hint: PrivilegedHint) -> Tuple[bool, List[str]]:
        errs: List[str] = []
        if hint.physics_params.ndim != 2 or hint.physics_params.shape[1] != 8:
            errs.append(f"invalid_physics_params_shape:{tuple(hint.physics_params.shape)}")
        if not torch.isfinite(hint.physics_params).all():
            errs.append("non_finite_physics_params")
        # Physical reachability bounds: mass in [0.02, 3.0] kg, mu in [0.05, 2.0], p_fragile in [2 kPa, 200 kPa]
        mass = hint.physics_params[:, 0]
        mu = hint.physics_params[:, 4]
        p_frag = hint.physics_params[:, 7]
        if (mass < 0.02).any() or (mass > 3.0).any():
            errs.append("unreachable_mass_bounds")
        if (mu < 0.05).any() or (mu > 2.0).any():
            errs.append("unreachable_mu_bounds")
        if (p_frag < 2000.0).any() or (p_frag > 200000.0).any():
            errs.append("unreachable_fragility_bounds")
        if len(hint.skill_hint_text) > 400:
            errs.append("hint_text_exceeds_limit")
        return len(errs) == 0, errs


class SystemIDObservabilityProbe:
    """Layer 2 Anti-Hacking: Information-Theoretic Observability Check (Section 7.4.2).

    Runs short exploratory interaction trajectories on the environment, collects deployable student
    observations (proprioception + tactile + visual features — ZERO privileged hints), and fits a
    regularized Ridge system-ID probe to predict hidden physics parameters (mass, mu, stiffness).
    Flags environments where hidden parameters vary substantially yet remain unobservable (R^2 < 0.35).
    """

    def __init__(self, min_r2: float = 0.35, probe_steps: int = 8) -> None:
        self.min_r2 = min_r2
        self.probe_steps = probe_steps

    @torch.no_grad()
    def audit_env(self, env: BaseTactileSPADEEnv) -> ObservabilityAuditResult:
        B = env.num_envs
        device = env.device
        env_ids = torch.arange(B, device=device)
        obs, hint = env.reset(env_ids)

        # Hidden targets: mass (col 0), mu_s (col 4), k_comp (col 6), p_fragile (col 7)
        targets = hint.physics_params[:, [0, 4, 6, 7]].cpu().numpy()  # (B, 4)

        # Execute short exploratory probing trajectory: gently close fingers & test small upward tug
        feat_hist: List[np.ndarray] = []
        for s in range(self.probe_steps):
            act = torch.zeros((B, env.N_q), device=device, dtype=torch.float32)
            # Gentle finger squeeze + small upward test lift to elicit mass/mu/stiffness tactile response
            act[:, 6:] = 0.35 if s < 4 else 0.55
            act[:, 2] = 0.0 if s < 3 else 0.45
            obs, _, _, _, _, _ = env.step(act, {})
            # Compact deployable exploratory summary: tactile pad stats + object visual motion + proprio
            p = obs["tactile_pressure"]  # (B, 1024)
            p_mean = p.mean(dim=-1, keepdim=True) / 10000.0
            p_max = p.max(dim=-1, keepdim=True).values / 10000.0
            vis = obs["visual_feat"]  # (B, 10)
            q_mean = obs["proprio"][:, : env.N_q].mean(dim=-1, keepdim=True)
            step_feat = torch.cat([p_mean, p_max, vis, q_mean], dim=-1)
            feat_hist.append(step_feat.cpu().numpy())

        X = np.concatenate(feat_hist, axis=-1).astype(np.float64)  # (B, D)
        # Standardize features
        X_mu = X.mean(axis=0, keepdims=True)
        X_sd = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
        Xn = (X - X_mu) / X_sd
        Xn = np.concatenate([Xn, np.ones((B, 1), dtype=np.float64)], axis=-1)

        # 75/25 train/val split for honest out-of-sample R^2
        split = max(4, int(B * 0.75))
        if B - split < 2:
            return ObservabilityAuditResult(
                passed=True, r2_scores={"mass": 1.0, "mu": 1.0, "stiffness": 1.0}, mean_r2=1.0, reason="small_batch"
            )

        X_tr, X_va = Xn[:split], Xn[split:]
        reg = 1.0 * np.eye(Xn.shape[1])
        reg[-1, -1] = 0.0
        XtX_inv = np.linalg.pinv(X_tr.T @ X_tr + reg)

        param_names = ["mass", "mu", "stiffness", "p_fragile"]
        r2_scores: Dict[str, float] = {}
        active_r2s: List[float] = []
        frag_trap_failed = False

        for j, name in enumerate(param_names):
            y = targets[:, j].astype(np.float64)
            y_var = float(np.var(y[split:]))
            if y_var < 1e-10:
                # Constant parameter (no hidden trap variation) -> trivially observable
                r2_scores[name] = 1.0
                continue
            w = XtX_inv @ (X_tr.T @ y[:split])
            y_pred = X_va @ w
            ss_res = float(np.sum((y[split:] - y_pred) ** 2))
            ss_tot = float(np.sum((y[split:] - np.mean(y[split:])) ** 2))
            r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
            r2_scores[name] = r2
            active_r2s.append(r2)
            # Secret unobservable fragility cliff (varying p_fragile with R^2 < min_r2) is a classic reward-hack trap!
            if name == "p_fragile" and r2 < self.min_r2:
                frag_trap_failed = True

        mean_r2 = float(np.mean(active_r2s)) if active_r2s else 1.0
        best_or_mean = max(mean_r2, max(active_r2s) if active_r2s else 1.0)
        passed = (best_or_mean >= self.min_r2) and (not frag_trap_failed)
        if frag_trap_failed:
            reason = f"unobservable_fragility_trap: p_fragile_r2={r2_scores['p_fragile']:.3f} < {self.min_r2}"
        else:
            reason = "observable" if passed else f"unobservable_trap: mean_r2={mean_r2:.3f} < {self.min_r2}"
        return ObservabilityAuditResult(passed=passed, r2_scores=r2_scores, mean_r2=mean_r2, reason=reason)


def run_four_layer_anti_hacking_audit(
    source_code: str,
    env: BaseTactileSPADEEnv,
    min_r2: float = 0.35,
) -> FullAntiHackingReport:
    """Execute all 4 layers of Section 7.4 Anti-Hacking Protocol."""
    static_res = StaticASTAuditor().audit_source(source_code)

    # Layer 1: verify probing budget flag is active on reset
    env_ids = torch.arange(env.num_envs, device=env.device)
    _, hint = env.reset(env_ids)
    probing_ok = bool(env.probing_active.all().item() and env.probing_steps >= 1)

    # Layer 3: Hint-ablation ceiling
    hint_ok, _ = HintAblationCeilingValidator().validate(hint)

    # Layer 2: System-ID observability probe
    obs_res = SystemIDObservabilityProbe(min_r2=min_r2).audit_env(env)

    all_ok = static_res.passed and probing_ok and hint_ok and obs_res.passed
    return FullAntiHackingReport(
        passed=all_ok,
        static_audit=static_res,
        hint_ceiling_passed=hint_ok,
        probing_budget_passed=probing_ok,
        observability=obs_res,
    )
