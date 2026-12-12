"""Stage 4.4: Sandboxed Tactile Environment Designer (ED) + Feasibility-Gated Hint-Regret GRPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Type
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tactile_spade.config import PipelineConfig
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel
from tactile_spade.stage3.corpus_index import CorpusEntry
from tactile_spade.stage4.anti_hacking import (
    FullAntiHackingReport,
    StaticASTAuditor,
    run_four_layer_anti_hacking_audit,
)
from tactile_spade.stage4.env_contract import BaseTactileSPADEEnv
from tactile_spade.stage4.memory import EnvironmentDossier, EnvironmentMemory, embed_environment
from tactile_spade.stage4.policies import PrivilegedHintedPolicy, TactileStudentPolicy


DOMAIN_FAMILIES = [
    "fragile_pinch",
    "low_mu_shear",
    "blind_occlusion",
    "articulated_detent",
    "deformable_compliance",
]

OBJECT_SHAPES = ["thin_cup", "cylinder", "box", "sphere"]


@dataclass
class CandidateEnvSpec:
    env_id: str
    class_name: str
    domain_family: str
    source_code: str
    action_indices: Tuple[int, int, int, int]  # (family_idx, frag_bin, mu_bin, occ_bin)
    old_log_prob: float


@dataclass
class ScreenedEnvOutcome:
    candidate: CandidateEnvSpec
    env_cls: Optional[Type[BaseTactileSPADEEnv]]
    scene_spec: Dict[str, Any]
    v_code: float
    r_hint: float
    r_student: float
    regret: float
    tac_err_excess: float
    ed_reward: float
    feasible: bool
    anti_hacking: Optional[FullAntiHackingReport]
    reason: str


def compile_sandboxed_env_class(source_code: str, class_name: str) -> Tuple[Optional[Type[BaseTactileSPADEEnv]], str]:
    """Static AST check + restricted namespace compilation for ED-generated TactileSPADEEnv subclasses."""
    static_res = StaticASTAuditor().audit_source(source_code)
    if not static_res.passed:
        return None, f"static_ast_failed:{','.join(static_res.violations)}"

    safe_builtins = {
        "dict": dict, "list": list, "tuple": tuple, "float": float, "int": int, "str": str,
        "bool": bool, "min": min, "max": max, "abs": abs, "len": len, "range": range,
        "super": super, "object": object, "__build_class__": __build_class__,
    }
    ns: Dict[str, Any] = {
        "__name__": f"spade_ed_{class_name}",
        "__builtins__": safe_builtins,
        "BaseTactileSPADEEnv": BaseTactileSPADEEnv,
        "Dict": Dict,
        "Any": Any,
        "torch": torch,
    }
    try:
        exec(compile(source_code, f"<spade_ed:{class_name}>", "exec"), ns, ns)
    except Exception as e:
        return None, f"compile_error:{e}"

    cls = ns.get(class_name)
    if cls is None or not isinstance(cls, type) or not issubclass(cls, BaseTactileSPADEEnv):
        return None, "missing_BaseTactileSPADEEnv_subclass"
    return cls, "ok"


@torch.no_grad()
def evaluate_policy_on_env(
    env: BaseTactileSPADEEnv,
    policy: nn.Module,
    is_hinted: bool,
    horizon: int = 24,
) -> Tuple[float, float, Dict[str, float]]:
    """Run vectorized GPU rollout evaluation returning normalized return in [0, 1], mean tactile error, and metrics."""
    B = env.num_envs
    device = env.device
    obs, hint = env.reset(torch.arange(B, device=device))

    total_r = torch.zeros((B,), device=device)
    total_succ = torch.zeros((B,), device=device)
    total_frag = torch.zeros((B,), device=device)
    total_slip = torch.zeros((B,), device=device)
    total_tac_err = torch.zeros((B,), device=device)
    total_force_mae = torch.zeros((B,), device=device)
    total_press_mae = torch.zeros((B,), device=device)
    total_chamfer = torch.zeros((B,), device=device)

    for _ in range(horizon):
        if is_hinted:
            out = policy(obs, hint, deterministic=True)
        else:
            out = policy(obs)
        obs, hint, r, _, _, metrics = env.step(out.action, out.to_tactile_pred_dict())
        total_r += r
        total_succ = torch.maximum(total_succ, metrics["task_succ"])
        total_frag += metrics["fragile_viol"]
        total_slip += metrics["slip_err"]
        total_tac_err += metrics["tac_err_total"]
        total_force_mae += metrics["force_mae"]
        total_press_mae += metrics["pressure_mae_pa"]
        total_chamfer += metrics["chamfer_m"]

    # Normalize episode return into [0, 1] using sigmoid-like bounded mapping over per-step mean reward
    mean_step_r = (total_r / max(horizon, 1)).mean().item()
    # Map typical step reward range [-0.6, 1.0] cleanly to [0, 1]
    norm_return = float(np.clip((mean_step_r + 0.35) / 1.15, 0.0, 1.0))
    mean_tac_err = float((total_tac_err / max(horizon, 1)).mean().item())

    stats = {
        "norm_return": norm_return,
        "task_success_rate": float(total_succ.mean().item()),
        "fragile_viol_rate": float((total_frag > 0).float().mean().item()),
        "mean_slip_err": float((total_slip / max(horizon, 1)).mean().item()),
        "mean_tac_err": mean_tac_err,
        "force_mae_n": float((total_force_mae / max(horizon, 1)).mean().item()),
        "pressure_mae_pa": float((total_press_mae / max(horizon, 1)).mean().item()),
        "chamfer_mm": float((total_chamfer / max(horizon, 1)).mean().item() * 1000.0),
    }
    return norm_return, mean_tac_err, stats


class TactileEnvironmentDesigner(nn.Module):
    """Trainable Environment Designer (theta_ED) updated via Clipped GRPO with KL regularization
    to reference designer (Section 6.4).

    Conditioned on a Corpus seed c ~ C and Memory dossiers m ~ M, generates executable sandboxed
    Python `TactileSPADEEnv` subclasses targeting the student policy's highest-regret tactile regimes.
    """

    def __init__(self, cfg: PipelineConfig, device: Optional[str] = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = torch.device(device or cfg.resolve_device())
        # Context encoding: [corpus_peak_p, corpus_shear, corpus_mu, mem_mean_regret, mem_entropy, iter_norm] -> 6-D
        self.backbone = nn.Sequential(
            nn.Linear(6, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        # 4 factorized categorical heads defining the generated TactileSPADEEnv code & physics curriculum:
        #   - domain family (5)
        #   - fragility ceiling level (4 bins: 12kPa, 16kPa, 22kPa, 32kPa)
        #   - friction mu level (4 bins: 0.25, 0.35, 0.48, 0.65)
        #   - visual occlusion level (4 bins: 0.10, 0.25, 0.45, 0.65)
        self.head_family = nn.Linear(64, len(DOMAIN_FAMILIES))
        self.head_frag = nn.Linear(64, 4)
        self.head_mu = nn.Linear(64, 4)
        self.head_occ = nn.Linear(64, 4)
        self.to(self.device)

        # Frozen reference copy for KL regularization in GRPO
        self.ref_state_dict = {k: v.detach().clone() for k, v in self.state_dict().items()}
        self.optimizer = torch.optim.Adam(self.parameters(), lr=3e-3)
        self._env_counter = 0

    def _encode_context(
        self,
        seed_entry: Optional[CorpusEntry],
        memory: EnvironmentMemory,
        iteration: int,
    ) -> torch.Tensor:
        if seed_entry is not None:
            c_p = seed_entry.peak_pressure_kpa / 30.0
            c_sh = seed_entry.peak_shear_normal_ratio
            c_mu = seed_entry.mu_static
        else:
            c_p, c_sh, c_mu = 0.5, 0.35, 0.45

        top_m = memory.retrieve_top_regret_dossiers(top_k=3)
        m_reg = float(np.mean([d.regret for d in top_m])) if top_m else 0.35
        m_ent = memory.diversity_entropy() / 3.0
        ctx = torch.tensor([[c_p, c_sh, c_mu, m_reg, m_ent, iteration / 10.0]], device=self.device, dtype=torch.float32)
        return ctx

    def _get_dists(self, ctx: torch.Tensor):
        h = self.backbone(ctx)
        return (
            torch.distributions.Categorical(logits=self.head_family(h)),
            torch.distributions.Categorical(logits=self.head_frag(h)),
            torch.distributions.Categorical(logits=self.head_mu(h)),
            torch.distributions.Categorical(logits=self.head_occ(h)),
        )

    def _render_env_python_code(
        self,
        class_name: str,
        family: str,
        frag_pa: float,
        mu_mid: float,
        occ: float,
        seed_uri: str,
    ) -> str:
        """Emit clean, self-contained, sandbox-safe TactileSPADEEnv Python subclass source code."""
        if family == "articulated_detent":
            task_type = "articulated_detent"
            shape = "cylinder"
            extents = (0.028, 0.028, 0.05)
            goal_offset = [0.0, 0.0, 0.0]
            detent = 0.12
            tags = ["articulated-detent", "precision-shear"]
            hint_txt = "Grip articulated knob securely and apply smooth rotational wrist torque past detent."
        elif family == "fragile_pinch":
            task_type = "lift"
            shape = "thin_cup"
            extents = (0.035, 0.035, 0.10)
            goal_offset = [0.0, 0.0, 0.09]
            detent = 0.0
            tags = ["fragile-pinch"]
            hint_txt = f"Regulate normal pinch pressure strictly below {frag_pa / 1000.0:.1f} kPa while lifting."
        elif family == "low_mu_shear":
            task_type = "lift"
            shape = "cylinder"
            extents = (0.032, 0.032, 0.115)
            goal_offset = [0.0, 0.0, 0.095]
            detent = 0.0
            tags = ["precision-shear"]
            hint_txt = f"Counter low friction (mu~{mu_mid:.2f}) with sufficient normal load to prevent slip."
        elif family == "blind_occlusion":
            task_type = "lift"
            shape = "box"
            extents = (0.048, 0.048, 0.075)
            goal_offset = [0.015, 0.015, 0.085]
            detent = 0.0
            tags = ["blind-regrasp", "in-hand-gait"]
            hint_txt = f"Localize 3D contacts from taxels under {int(occ * 100)}% visual occlusion."
        else:
            task_type = "lift"
            shape = "cylinder"
            extents = (0.036, 0.036, 0.105)
            goal_offset = [0.0, 0.0, 0.088]
            detent = 0.0
            tags = ["deformable-compliance", "fragile-pinch"]
            hint_txt = "Probe elastomer compliance gently before lifting to avoid crushing deformable wall."

        mass_lo = round(max(0.08, 0.11 if family == "fragile_pinch" else 0.16), 3)
        mass_hi = round(mass_lo + 0.11, 3)
        mu_lo = round(max(0.22, mu_mid - 0.06), 3)
        mu_hi = round(min(0.85, mu_mid + 0.08), 3)
        k_lo = 0.95e5 if family == "deformable_compliance" else 1.4e5
        k_hi = 2.15e5 if family == "deformable_compliance" else 2.4e5

        return f'''class {class_name}(BaseTactileSPADEEnv):
    """Auto-generated SPADE Tactile Environment ({family})."""

    def get_scene_spec(self) -> Dict[str, Any]:
        return {{
            "env_name": "{class_name}",
            "domain_family": "{family}",
            "task_type": "{task_type}",
            "object_uri": "{seed_uri}",
            "object_shape": "{shape}",
            "object_extents": {extents},
            "goal_offset": {goal_offset},
            "goal_dof": 0.70,
            "detent_torque_nm": {detent},
            "fragility_ceiling_pa": {frag_pa:.1f},
            "v_slip_max": 0.022,
            "visual_occlusion": {occ:.2f},
            "domain_randomization": {{
                "mass_kg": ({mass_lo}, {mass_hi}),
                "mu_static": ({mu_lo}, {mu_hi}),
                "stiffness_eff": ({k_lo:.1f}, {k_hi:.1f}),
            }},
            "tactile_taxonomy_tags": {tags!r},
            "skill_hint_text": "{hint_txt}",
            "cosmos_prompt": "Egocentric POV of a robotic dexterous hand performing {family.replace('_', ' ')} on a cluttered bench.",
        }}
'''

    @torch.no_grad()
    def sample_candidate_group(
        self,
        group_size: int,
        seed_entry: Optional[CorpusEntry],
        memory: EnvironmentMemory,
        iteration: int,
    ) -> Tuple[List[CandidateEnvSpec], torch.Tensor]:
        ctx = self._encode_context(seed_entry, memory, iteration)
        d_fam, d_frag, d_mu, d_occ = self._get_dists(ctx)

        frag_bins = [13500.0, 17500.0, 23000.0, 32000.0]
        mu_bins = [0.26, 0.36, 0.48, 0.62]
        occ_bins = [0.12, 0.25, 0.45, 0.65]
        seed_uri = f"corpus://{seed_entry.episode_id}" if seed_entry else "simready://cups/thin_paper_cup.usd"

        cands: List[CandidateEnvSpec] = []
        for _ in range(group_size):
            self._env_counter += 1
            a_fam = d_fam.sample()
            a_frag = d_frag.sample()
            a_mu = d_mu.sample()
            a_occ = d_occ.sample()
            lp = (
                d_fam.log_prob(a_fam)
                + d_frag.log_prob(a_frag)
                + d_mu.log_prob(a_mu)
                + d_occ.log_prob(a_occ)
            ).item()

            fam = DOMAIN_FAMILIES[int(a_fam.item())]
            frag_pa = frag_bins[int(a_frag.item())]
            mu_mid = mu_bins[int(a_mu.item())]
            occ = occ_bins[int(a_occ.item())]
            # Keep fragility & friction physically mutually feasible (don't make both impossibly tight)
            if mu_mid < 0.30 and frag_pa < 16000.0:
                frag_pa = 22000.0

            env_id = f"spade_iter{iteration:02d}_env{self._env_counter:04d}"
            cls_name = f"SpadeEnv_{iteration:02d}_{self._env_counter:04d}"
            src = self._render_env_python_code(cls_name, fam, frag_pa, mu_mid, occ, seed_uri)
            cands.append(
                CandidateEnvSpec(
                    env_id=env_id,
                    class_name=cls_name,
                    domain_family=fam,
                    source_code=src,
                    action_indices=(int(a_fam.item()), int(a_frag.item()), int(a_mu.item()), int(a_occ.item())),
                    old_log_prob=float(lp),
                )
            )
        return cands, ctx

    def screen_candidate(
        self,
        cand: CandidateEnvSpec,
        robot: RobotHandURDFModel,
        pi_hint: PrivilegedHintedPolicy,
        pi_student: TactileStudentPolicy,
        memory: EnvironmentMemory,
        num_eval_envs: int = 32,
        eval_horizon: int = 20,
    ) -> ScreenedEnvOutcome:
        """Execute Section 6.4.1–6.4.3 Screening:
          1. AST safety + sandboxed compile + 50-step NaN stability unit test + 4-layer Anti-Hacking Audit
          2. Vectorized GPU rollout evaluation of pi_hint and pi_student
          3. Feasibility-Gated Tactile Hint-Regret Reward R_ED(e_i)
        """
        cls, compile_msg = compile_sandboxed_env_class(cand.source_code, cand.class_name)
        if cls is None:
            return ScreenedEnvOutcome(
                candidate=cand, env_cls=None, scene_spec={}, v_code=0.0,
                r_hint=0.0, r_student=0.0, regret=0.0, tac_err_excess=0.0,
                ed_reward=-1.0, feasible=False, anti_hacking=None, reason=compile_msg,
            )

        try:
            env = cls(
                cfg=self.cfg,
                robot=robot,
                num_envs=num_eval_envs,
                episode_len=max(eval_horizon, 50),
                device=str(self.device),
            )
            scene_spec = env.get_scene_spec()
            # 50-step random stability unit test (NaN-free physics check)
            env.reset(torch.arange(num_eval_envs, device=self.device))
            for _ in range(50):
                rand_a = torch.empty((num_eval_envs, robot.num_dof), device=self.device).uniform_(-0.5, 0.5)
                next_obs, _, r, _, _, _ = env.step(rand_a, {})
                if not torch.isfinite(r).all() or not torch.isfinite(next_obs["tactile_pressure"]).all():
                    raise ValueError("NaN_physics_instability")
        except Exception as e:
            return ScreenedEnvOutcome(
                candidate=cand, env_cls=None, scene_spec={}, v_code=0.0,
                r_hint=0.0, r_student=0.0, regret=0.0, tac_err_excess=0.0,
                ed_reward=-1.0, feasible=False, anti_hacking=None, reason=f"runtime_fail:{e}",
            )

        # Layer 1-4 Anti-Hacking & Active-Touch Observability Audit
        ah_report = run_four_layer_anti_hacking_audit(
            cand.source_code, env, min_r2=self.cfg.stage4.observability_min_r2
        )
        if not ah_report.passed:
            return ScreenedEnvOutcome(
                candidate=cand, env_cls=cls, scene_spec=scene_spec, v_code=0.0,
                r_hint=0.0, r_student=0.0, regret=0.0, tac_err_excess=0.0,
                ed_reward=0.0, feasible=False, anti_hacking=ah_report,
                reason=f"anti_hacking_rejected:{ah_report.observability.reason}",
            )

        # Vectorized GPU rollouts for pi_hint and pi_student
        r_hint, tac_err_hint, _ = evaluate_policy_on_env(env, pi_hint, is_hinted=True, horizon=eval_horizon)
        r_student, tac_err_student, _ = evaluate_policy_on_env(env, pi_student, is_hinted=False, horizon=eval_horizon)

        tau_feas = self.cfg.stage4.feasibility_threshold
        feasible = r_hint >= tau_feas
        regret = max(0.0, r_hint - r_student)
        tac_err_excess = max(0.0, tac_err_student - tac_err_hint)

        emb = embed_environment(scene_spec, cand.source_code)
        max_sim = memory.max_cosine_similarity(emb)

        # Section 6.4 Eq: Feasibility-Gated Tactile Hint-Regret Reward R_ED(e_i)
        if feasible:
            r_ed = (
                regret * (1.0 + self.cfg.stage4.tactile_err_amplifier * min(tac_err_excess, 3.0))
                - self.cfg.stage4.dedup_lambda * max_sim
            )
        else:
            r_ed = -self.cfg.stage4.dedup_lambda * max_sim

        return ScreenedEnvOutcome(
            candidate=cand,
            env_cls=cls,
            scene_spec=scene_spec,
            v_code=1.0,
            r_hint=r_hint,
            r_student=r_student,
            regret=regret,
            tac_err_excess=tac_err_excess,
            ed_reward=float(r_ed),
            feasible=feasible,
            anti_hacking=ah_report,
            reason="ok" if feasible else f"infeasible:r_hint={r_hint:.3f}<{tau_feas}",
        )

    def grpo_update(
        self,
        ctx: torch.Tensor,
        outcomes: List[ScreenedEnvOutcome],
        epochs: int = 2,
    ) -> Dict[str, float]:
        """Section 6.4.4: Group-Relative Policy Optimization (GRPO) with clipped ratio & KL regularization."""
        if len(outcomes) < 2:
            return {"grpo_loss": 0.0, "kl_div": 0.0, "mean_ed_reward": 0.0}

        rewards = torch.tensor([o.ed_reward for o in outcomes], device=self.device, dtype=torch.float32)
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
        old_lps = torch.tensor([o.candidate.old_log_prob for o in outcomes], device=self.device, dtype=torch.float32)
        acts = [o.candidate.action_indices for o in outcomes]

        # Precompute reference policy log-probs for KL penalty
        cur_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
        with torch.no_grad():
            self.load_state_dict(self.ref_state_dict)
            ref_dists = self._get_dists(ctx)
            ref_lps = torch.stack(
                [
                    sum(
                        ref_dists[h].log_prob(torch.tensor([a[h]], device=self.device)).squeeze(0)
                        for h in range(4)
                    )
                    for a in acts
                ]
            )
        self.load_state_dict(cur_state)

        eps = self.cfg.stage4.grpo_clip_eps
        kl_beta = self.cfg.stage4.grpo_kl_beta
        last_loss = 0.0
        last_kl = 0.0

        for _ in range(epochs):
            dists = self._get_dists(ctx)
            new_lps = torch.stack(
                [
                    sum(
                        dists[h].log_prob(torch.tensor([a[h]], device=self.device)).squeeze(0)
                        for h in range(4)
                    )
                    for a in acts
                ]
            )
            ratios = torch.exp(torch.clamp(new_lps - old_lps, -5.0, 5.0))
            surr1 = ratios * adv
            surr2 = torch.clamp(ratios, 1.0 - eps, 1.0 + eps) * adv
            policy_loss = -torch.minimum(surr1, surr2).mean()
            kl = torch.mean(torch.exp(ref_lps - new_lps) - (ref_lps - new_lps) - 1.0).clamp(min=0.0)
            loss = policy_loss + kl_beta * kl

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()

            last_loss = float(loss.item())
            last_kl = float(kl.item())

        return {
            "grpo_loss": last_loss,
            "kl_div": last_kl,
            "mean_ed_reward": float(rewards.mean().item()),
        }
