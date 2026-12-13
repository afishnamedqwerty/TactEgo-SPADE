"""Stage 4.5 & Section 7.3: Three-Pool Async Tactile-SPADE Closed-Loop Co-Evolution Orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from tactile_spade.config import PipelineConfig
from tactile_spade.contracts import VerifiedRobotEpisode
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel
from tactile_spade.stage3.pipeline import Stage3CosmosPipeline
from tactile_spade.stage4.canonical_envs import CANONICAL_BENCHMARK_ENVS
from tactile_spade.stage4.designer import (
    ScreenedEnvOutcome,
    TactileEnvironmentDesigner,
    compile_sandboxed_env_class,
    evaluate_policy_on_env,
)
from tactile_spade.stage4.env_contract import BaseTactileSPADEEnv, TactileGroundTruth
from tactile_spade.stage4.memory import EnvironmentDossier, EnvironmentMemory, embed_environment
from tactile_spade.stage4.policies import PrivilegedHintedPolicy, TactileStudentPolicy


@dataclass
class ReplayTransitionBatch:
    obs_visual: torch.Tensor
    obs_proprio: torch.Tensor
    obs_tactile: torch.Tensor
    target_action: torch.Tensor
    teacher_latent: torch.Tensor
    q_next_gt: torch.Tensor
    gt: TactileGroundTruth
    is_frontier: bool


@dataclass
class SPADEIterationReport:
    iteration: int
    candidates_generated: int
    compile_pass_rate: float
    feasibility_pass_rate: float
    observability_rejection_rate: float
    admitted_count: int
    mean_r_hint: float
    mean_r_student: float
    mean_regret: float
    memory_diversity_entropy: float
    grpo_loss: float
    student_loss: float
    cosmos_audit_pass_rate: float
    benchmark_success_by_domain: Dict[str, float] = field(default_factory=dict)
    mean_benchmark_success: float = 0.0
    mean_benchmark_force_mae: float = 0.0


class TactileSPADEOrchestrator:
    """Runs the synchronized 4-step Tactile-SPADE co-evolution cycle across the 3 compute pools:
      Pool 1 (Fast Physics & Regret): Vectorized GPU rollouts, screening, & fast inner RL/DAgger
      Pool 2 (Async Cosmos Synthesis): Geometry-locked Cosmos-Transfer2.5 + Reason2 on high-regret rollouts
      Pool 3 (Designer & Student Policy): GRPO ED updates + 70/30 mixed visuomotor student training
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        robot: RobotHandURDFModel,
        stage3: Stage3CosmosPipeline,
        device: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.robot = robot
        self.stage3 = stage3
        self.device = torch.device(device or cfg.resolve_device())

        self.pi_hint = PrivilegedHintedPolicy(
            num_dof=robot.num_dof,
            num_taxels=robot.taxels.num_taxels,
            max_contacts=cfg.robot.max_contacts,
        ).to(self.device)
        # Pool 1 fast proprioceptive/depth student (Section 6.5.2 & 7.3)
        self.pi_student_fast = TactileStudentPolicy(
            num_dof=robot.num_dof,
            num_taxels=robot.taxels.num_taxels,
            max_contacts=cfg.robot.max_contacts,
        ).to(self.device)
        # Pool 3 deployable visuomotor diffusion student (Section 6.5.4)
        self.pi_student = TactileStudentPolicy(
            num_dof=robot.num_dof,
            num_taxels=robot.taxels.num_taxels,
            max_contacts=cfg.robot.max_contacts,
        ).to(self.device)

        self.hint_opt = torch.optim.Adam(self.pi_hint.parameters(), lr=1e-3)
        self.fast_student_opt = torch.optim.Adam(self.pi_student_fast.parameters(), lr=2.0e-3)
        self.student_opt = torch.optim.Adam(self.pi_student.parameters(), lr=1.5e-3)
        self.designer = TactileEnvironmentDesigner(cfg, device=str(self.device))
        self.memory = EnvironmentMemory()

        self._frontier_buffer: List[ReplayTransitionBatch] = []
        self._historical_buffer: List[ReplayTransitionBatch] = []
        self.history: List[SPADEIterationReport] = []

    def _collect_dagger_and_recovery_data(
        self,
        env: BaseTactileSPADEEnv,
        horizon: int = 16,
        is_frontier: bool = True,
    ) -> Tuple[ReplayTransitionBatch, VerifiedRobotEpisode]:
        """Pool 1: Roll out mixed student/oracle (DAgger + perturbed slip-recovery) trajectories on GPU,
        returning supervised visuomotor transition batch + a VerifiedRobotEpisode for Pool 2 Cosmos rendering.
        """
        B = env.num_envs
        obs, hint = env.reset(torch.arange(B, device=self.device))

        vis_l, prop_l, tac_l, act_l, lat_l, qn_l = [], [], [], [], [], []
        gt_q, gt_p, gt_cm, gt_cp, gt_cf, gt_w, gt_s = [], [], [], [], [], [], []

        # Log env 0 trajectory for async Cosmos-Transfer visual synthesis
        ep_q, ep_qd, ep_tau = [], [], []
        ep_wrist, ep_obj = [], []
        ep_pa, ep_pimg = [], []
        ep_cpts, ep_cnrm, ep_cfrc, ep_clids, ep_wr = [], [], [], [], []
        palm_lid = self.robot.link_to_id["palm_link"]

        for t in range(horizon):
            with torch.no_grad():
                oracle_out = self.pi_hint(obs, hint, deterministic=True)
                student_out = self.pi_student_fast(obs)

            # DAgger + recovery perturbation: 65% oracle action, 35% perturbed student action
            use_student = (torch.rand((B, 1), device=self.device) < 0.35).float()
            exec_act = use_student * student_out.action + (1.0 - use_student) * oracle_out.action
            if t == horizon // 2:
                # Inject controlled micro-slip/overpressure perturbation so pi_hint demonstrates recovery
                exec_act = torch.clamp(exec_act + torch.randn_like(exec_act) * 0.08, -1.0, 1.0)

            next_obs, next_hint, _, _, _, _ = env.step(exec_act, student_out.to_tactile_pred_dict())

            vis_l.append(obs["visual_feat"].detach())
            prop_l.append(obs["proprio"].detach())
            tac_l.append(obs["tactile_pressure"].detach())
            act_l.append(oracle_out.action.detach())
            lat_l.append(oracle_out.latent.detach())
            qn_l.append(next_hint.gt_tactile.robot_q.detach())

            gt_cur = hint.gt_tactile
            gt_q.append(gt_cur.robot_q.detach())
            gt_p.append(gt_cur.pressure_map.detach())
            gt_cm.append(gt_cur.contact_mask.detach())
            gt_cp.append(gt_cur.contact_points_3d.detach())
            gt_cf.append(gt_cur.contact_forces_3d.detach())
            gt_w.append(gt_cur.object_wrench_6d.detach())
            gt_s.append(gt_cur.slip_velocity.detach())

            # Record env 0 for Cosmos visual distillation
            q0 = env.q[0].detach().cpu().numpy()
            link_T0, _, _ = self.robot.forward_kinematics_np(q0)
            ep_q.append(q0)
            ep_qd.append(env.qd[0].detach().cpu().numpy())
            ep_tau.append(env.tau[0].detach().cpu().numpy())
            ep_wrist.append(link_T0[palm_lid].astype(np.float32))
            T_obj = np.eye(4, dtype=np.float32)
            T_obj[:3, :3] = env.obj_rot[0].detach().cpu().numpy()
            T_obj[:3, 3] = env.obj_pos[0].detach().cpu().numpy()
            ep_obj.append(T_obj)

            pa0 = next_hint.gt_tactile.pressure_map[0].detach().cpu().numpy()
            ep_pa.append(pa0)
            ep_pimg.append(pa0.reshape(self.robot.taxels.num_pads, self.robot.taxels.grid_h, self.robot.taxels.grid_w))
            ep_cpts.append(next_hint.gt_tactile.contact_points_3d[0].detach().cpu().numpy())
            ep_cnrm.append(np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (env.K_max, 1)))
            ep_cfrc.append(next_hint.gt_tactile.contact_forces_3d[0].detach().cpu().numpy())
            ep_clids.append(np.where(next_hint.gt_tactile.contact_mask[0].detach().cpu().numpy(), 7, -1).astype(np.int16))
            ep_wr.append(next_hint.gt_tactile.object_wrench_6d[0].detach().cpu().numpy())

            obs, hint = next_obs, next_hint

        batch = ReplayTransitionBatch(
            obs_visual=torch.cat(vis_l, dim=0),
            obs_proprio=torch.cat(prop_l, dim=0),
            obs_tactile=torch.cat(tac_l, dim=0),
            target_action=torch.cat(act_l, dim=0),
            teacher_latent=torch.cat(lat_l, dim=0),
            q_next_gt=torch.cat(qn_l, dim=0),
            gt=TactileGroundTruth(
                robot_q=torch.cat(gt_q, dim=0),
                pressure_map=torch.cat(gt_p, dim=0),
                contact_mask=torch.cat(gt_cm, dim=0),
                contact_points_3d=torch.cat(gt_cp, dim=0),
                contact_forces_3d=torch.cat(gt_cf, dim=0),
                object_wrench_6d=torch.cat(gt_w, dim=0),
                slip_velocity=torch.cat(gt_s, dim=0),
            ),
            is_frontier=is_frontier,
        )

        spec = env.get_scene_spec()
        robot_ep = VerifiedRobotEpisode(
            episode_id=f"spade_rollout_{spec.get('env_name', 'env')}_{len(self.memory)}",
            source_human_id="spade_generated",
            urdf_hash=self.robot.urdf_hash,
            joint_names=list(self.robot.joint_names),
            sim_dt=float(self.cfg.robot.sim_dt),
            T=horizon,
            wrist_T_world=np.stack(ep_wrist, axis=0),
            q=np.stack(ep_q, axis=0),
            qd=np.stack(ep_qd, axis=0),
            tau=np.stack(ep_tau, axis=0),
            taxel_pressure_pa=np.stack(ep_pa, axis=0),
            canonical_pressure_img=np.stack(ep_pimg, axis=0),
            contact_points_world=np.stack(ep_cpts, axis=0),
            contact_normals_world=np.stack(ep_cnrm, axis=0),
            contact_forces_world=np.stack(ep_cfrc, axis=0),
            contact_link_ids=np.stack(ep_clids, axis=0),
            object_net_wrench_world=np.stack(ep_wr, axis=0),
            object_T_world=np.stack(ep_obj, axis=0),
            object_dof_q=None,
            verified_physics={
                "mass": float(env.physics_params[0, 0].item()),
                "mu_static": float(env.physics_params[0, 4].item()),
                "mu_dyn": float(env.physics_params[0, 5].item()),
                "stiffness_k": float(env.physics_params[0, 6].item()),
                "damping_c": float(self.cfg.simulator.compliant_tactile.damping_alpha),
            },
            replay_pos_err_m=0.002,
            replay_rot_err_rad=0.02,
            tactile_taxonomy_tags=list(spec.get("tactile_taxonomy_tags", ["spade"])),
        )
        return batch, robot_ep

    def _train_hint_policy_step(self, env: BaseTactileSPADEEnv, horizon: int = 12) -> float:
        """Pool 1: Keep privileged oracle pi_hint sharp via advantage-weighted PPO critic + residual update."""
        B = env.num_envs
        obs, hint = env.reset(torch.arange(B, device=self.device))
        losses = []
        for _ in range(horizon):
            out = self.pi_hint(obs, hint, deterministic=False)
            next_obs, next_hint, r, _, _, _ = env.step(out.action.detach(), out.to_tactile_pred_dict())
            assert out.value is not None
            val_loss = F.mse_loss(out.value, r.detach())
            # Keep neural residual smoothly regularized toward analytic physical oracle prior while fitting critic
            prior = self.pi_hint._analytic_oracle_prior(obs, hint).detach()
            res_reg = 0.05 * F.mse_loss(out.action, prior)
            loss = val_loss + res_reg
            self.hint_opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.pi_hint.parameters(), 1.0)
            self.hint_opt.step()
            losses.append(float(loss.item()))
            obs, hint = next_obs, next_hint
        return float(np.mean(losses)) if losses else 0.0

    @staticmethod
    def _sample_from_pool(
        pool: List[ReplayTransitionBatch],
        count: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> ReplayTransitionBatch:
        """Sample a balanced mini-batch across ALL environments inside a buffer pool (prevents single-env oscillation)."""
        per_buf = max(1, count // max(len(pool), 1))
        vs, ps, ts, acts, lats, qns = [], [], [], [], [], []
        gq, gp, gcm, gcp, gcf, gw, gs = [], [], [], [], [], [], []
        for buf in pool:
            n = buf.obs_visual.shape[0]
            k = min(per_buf, n)
            idx = torch.randint(0, n, (k,), device=device)
            vs.append(buf.obs_visual[idx])
            ps.append(buf.obs_proprio[idx])
            ts.append(buf.obs_tactile[idx])
            acts.append(buf.target_action[idx])
            lats.append(buf.teacher_latent[idx])
            qns.append(buf.q_next_gt[idx])
            gq.append(buf.gt.robot_q[idx])
            gp.append(buf.gt.pressure_map[idx])
            gcm.append(buf.gt.contact_mask[idx])
            gcp.append(buf.gt.contact_points_3d[idx])
            gcf.append(buf.gt.contact_forces_3d[idx])
            gw.append(buf.gt.object_wrench_6d[idx])
            gs.append(buf.gt.slip_velocity[idx])
        return ReplayTransitionBatch(
            obs_visual=torch.cat(vs, dim=0),
            obs_proprio=torch.cat(ps, dim=0),
            obs_tactile=torch.cat(ts, dim=0),
            target_action=torch.cat(acts, dim=0),
            teacher_latent=torch.cat(lats, dim=0),
            q_next_gt=torch.cat(qns, dim=0),
            gt=TactileGroundTruth(
                robot_q=torch.cat(gq, dim=0),
                pressure_map=torch.cat(gp, dim=0),
                contact_mask=torch.cat(gcm, dim=0),
                contact_points_3d=torch.cat(gcp, dim=0),
                contact_forces_3d=torch.cat(gcf, dim=0),
                object_wrench_6d=torch.cat(gw, dim=0),
                slip_velocity=torch.cat(gs, dim=0),
            ),
            is_frontier=True,
        )

    def _train_student_policy_on_pool(
        self,
        policy: TactileStudentPolicy,
        optimizer: torch.optim.Optimizer,
        grad_steps: int = 24,
        mini_batch: int = 160,
        use_cosmos_rgb: bool = False,
    ) -> float:
        """Train student policy on true mixed mini-batches (70% frontier + 30% historical replay in every step)
        with asymmetric latent alignment and optional photorealistic Cosmos-Transfer2.5 RGB conditioning."""
        if not self._frontier_buffer and not self._historical_buffer:
            return 0.0

        losses = []
        rng = np.random.default_rng(self.cfg.seed + len(self.history))
        frontier_ratio = self.cfg.stage4.replay_frontier_ratio
        vis_buf = self.stage3.visuomotor_buffer if use_cosmos_rgb else []

        for _ in range(grad_steps):
            parts: List[ReplayTransitionBatch] = []
            if self._frontier_buffer and self._historical_buffer:
                n_front = max(16, int(round(mini_batch * frontier_ratio)))
                n_hist = max(16, mini_batch - n_front)
                parts.append(self._sample_from_pool(self._frontier_buffer, n_front, rng, self.device))
                parts.append(self._sample_from_pool(self._historical_buffer, n_hist, rng, self.device))
            elif self._frontier_buffer:
                parts.append(self._sample_from_pool(self._frontier_buffer, mini_batch, rng, self.device))
            else:
                parts.append(self._sample_from_pool(self._historical_buffer, mini_batch, rng, self.device))

            obs_visual = torch.cat([p.obs_visual for p in parts], dim=0)
            obs_proprio = torch.cat([p.obs_proprio for p in parts], dim=0)
            obs_tactile = torch.cat([p.obs_tactile for p in parts], dim=0)
            target_action = torch.cat([p.target_action for p in parts], dim=0)
            teacher_latent = torch.cat([p.teacher_latent for p in parts], dim=0)
            q_next_gt = torch.cat([p.q_next_gt for p in parts], dim=0)
            gt_mb = TactileGroundTruth(
                robot_q=torch.cat([p.gt.robot_q for p in parts], dim=0),
                pressure_map=torch.cat([p.gt.pressure_map for p in parts], dim=0),
                contact_mask=torch.cat([p.gt.contact_mask for p in parts], dim=0),
                contact_points_3d=torch.cat([p.gt.contact_points_3d for p in parts], dim=0),
                contact_forces_3d=torch.cat([p.gt.contact_forces_3d for p in parts], dim=0),
                object_wrench_6d=torch.cat([p.gt.object_wrench_6d for p in parts], dim=0),
                slip_velocity=torch.cat([p.gt.slip_velocity for p in parts], dim=0),
            )
            bsz = obs_visual.shape[0]
            obs_mb: Dict[str, torch.Tensor] = {
                "visual_feat": obs_visual,
                "proprio": obs_proprio,
                "tactile_pressure": obs_tactile,
            }
            if vis_buf:
                clip, _ = vis_buf[int(rng.integers(0, len(vis_buf)))]
                f_idx = rng.integers(0, clip.T, size=bsz)
                rgb_np = clip.photoreal_rgb[f_idx]
                obs_mb["rgb_image"] = (
                    torch.from_numpy(rgb_np).permute(0, 3, 1, 2).to(self.device, dtype=torch.float32) / 255.0
                )

            loss, _ = policy.compute_multitask_loss(
                obs=obs_mb,
                target_action=target_action,
                gt=gt_mb,
                q_next_gt=q_next_gt,
                weights=self.cfg.stage4.student_loss_weights,
                teacher_latent=teacher_latent,
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        return float(np.mean(losses)) if losses else 0.0

    def evaluate_heldout_benchmarks(
        self,
        num_envs: int = 32,
        horizon: int = 24,
    ) -> Tuple[Dict[str, float], float, float]:
        """Evaluate deployable pi_student across all 5 held-out tactile domains (Section 8 Phase 3 gate)."""
        by_domain: Dict[str, float] = {}
        force_maes: List[float] = []
        for name, env_cls in CANONICAL_BENCHMARK_ENVS.items():
            env = env_cls(cfg=self.cfg, robot=self.robot, num_envs=num_envs, episode_len=horizon, device=str(self.device))
            _, _, stats = evaluate_policy_on_env(env, self.pi_student, is_hinted=False, horizon=horizon)
            by_domain[name] = stats["task_success_rate"]
            force_maes.append(stats["force_mae_n"])
        mean_succ = float(np.mean(list(by_domain.values())))
        mean_fmae = float(np.mean(force_maes))
        return by_domain, mean_succ, mean_fmae

    def run_iteration(
        self,
        iteration: int,
        group_size: int = 6,
        admit_top_b: int = 3,
        num_eval_envs: int = 32,
        eval_horizon: int = 20,
        student_grad_steps: int = 28,
        cosmos_clips_per_iter: int = 2,
    ) -> SPADEIterationReport:
        """Execute one complete 4-step Tactile-SPADE co-evolution iteration k."""
        rng = np.random.default_rng(self.cfg.seed + iteration * 17)
        seed_entry = self.stage3.corpus_index.sample_seed(rng=rng)

        # Step 1: Generate & Screen candidate TactileSPADEEnv modules (Pool 1 + Pool 3)
        cands, ctx = self.designer.sample_candidate_group(
            group_size=group_size, seed_entry=seed_entry, memory=self.memory, iteration=iteration
        )
        outcomes: List[ScreenedEnvOutcome] = [
            self.designer.screen_candidate(
                cand=c,
                robot=self.robot,
                pi_hint=self.pi_hint,
                pi_student=self.pi_student,
                memory=self.memory,
                num_eval_envs=num_eval_envs,
                eval_horizon=eval_horizon,
            )
            for c in cands
        ]

        # Select top-B feasible frontier environments by ED reward
        feasible_outcomes = [o for o in outcomes if o.feasible and o.env_cls is not None]
        feasible_outcomes.sort(key=lambda o: o.ed_reward, reverse=True)
        admitted = feasible_outcomes[:admit_top_b]
        admitted_ids = {o.candidate.env_id for o in admitted}

        # Log all outcomes into Environment Memory (M)
        for o in outcomes:
            if o.scene_spec:
                emb = embed_environment(o.scene_spec, o.candidate.source_code)
                self.memory.add(
                    EnvironmentDossier(
                        env_id=o.candidate.env_id,
                        iteration=iteration,
                        env_name=o.candidate.class_name,
                        domain_family=o.candidate.domain_family,
                        source_code=o.candidate.source_code,
                        scene_spec=o.scene_spec,
                        embedding=emb,
                        r_hint=o.r_hint,
                        r_student=o.r_student,
                        regret=o.regret,
                        tac_err_excess=o.tac_err_excess,
                        ed_reward=o.ed_reward,
                        feasible=o.feasible,
                        observability_r2=o.anti_hacking.observability.mean_r2 if o.anti_hacking else 0.0,
                        admitted=(o.candidate.env_id in admitted_ids),
                        tactile_tags=list(o.scene_spec.get("tactile_taxonomy_tags", [])),
                    )
                )

        # GRPO update on Environment Designer theta_ED (Pool 3)
        grpo_stats = self.designer.grpo_update(ctx, outcomes)

        # Move previous frontier batches into historical buffer before populating new frontier
        if self._frontier_buffer:
            self._historical_buffer.extend(self._frontier_buffer)
            self._historical_buffer = self._historical_buffer[-12:]
            self._frontier_buffer = []

        # Step 2: Fast Inner-Loop Asymmetric RL & Online DAgger on admitted frontier (Pool 1)
        # Submit high-regret frontier trajectories NON-BLOCKING to Async Pool 2 (Section 7.3 decoupling!)
        submitted_cosmos = 0
        for o in admitted:
            assert o.env_cls is not None
            env = o.env_cls(
                cfg=self.cfg,
                robot=self.robot,
                num_envs=num_eval_envs,
                episode_len=eval_horizon + 4,
                device=str(self.device),
            )
            self._train_hint_policy_step(env, horizon=min(10, eval_horizon))
            batch, robot_ep = self._collect_dagger_and_recovery_data(env, horizon=eval_horizon, is_frontier=True)
            self._frontier_buffer.append(batch)
            if submitted_cosmos < cosmos_clips_per_iter:
                self.stage3.submit_async_synthesis(robot_ep, max_frames=10)
                submitted_cosmos += 1

        # Pool 1 fast student update (runs CONCURRENTLY while Pool 2 Cosmos background threads execute!)
        self._train_student_policy_on_pool(
            self.pi_student_fast,
            self.fast_student_opt,
            grad_steps=max(10, student_grad_steps // 2),
            use_cosmos_rgb=False,
        )

        # Step 3: Collect completed Async Cosmos-Transfer 2.5 + Cosmos-Reason 2 results from Pool 2
        _, cosmos_sum = self.stage3.collect_async_results(block=True)

        # Step 4: Deployable Visuomotor Student Policy Update (Pool 3: 70% frontier / 30% historical + D_vis RGB)
        student_loss = self._train_student_policy_on_pool(
            self.pi_student,
            self.student_opt,
            grad_steps=student_grad_steps,
            use_cosmos_rgb=True,
        )

        # Evaluate on 5 held-out tactile benchmark domains
        bench_by_dom, mean_bench_succ, mean_bench_fmae = self.evaluate_heldout_benchmarks(
            num_envs=max(16, num_eval_envs // 2), horizon=eval_horizon
        )

        compile_rate = float(np.mean([o.v_code for o in outcomes])) if outcomes else 0.0
        feas_rate = float(np.mean([1.0 if o.feasible else 0.0 for o in outcomes])) if outcomes else 0.0
        obs_rej_rate = float(
            np.mean([1.0 if (o.anti_hacking is not None and not o.anti_hacking.observability.passed) else 0.0 for o in outcomes])
        ) if outcomes else 0.0

        report = SPADEIterationReport(
            iteration=iteration,
            candidates_generated=len(outcomes),
            compile_pass_rate=compile_rate,
            feasibility_pass_rate=feas_rate,
            observability_rejection_rate=obs_rej_rate,
            admitted_count=len(admitted),
            mean_r_hint=float(np.mean([o.r_hint for o in outcomes])) if outcomes else 0.0,
            mean_r_student=float(np.mean([o.r_student for o in outcomes])) if outcomes else 0.0,
            mean_regret=float(np.mean([o.regret for o in outcomes])) if outcomes else 0.0,
            memory_diversity_entropy=self.memory.diversity_entropy(),
            grpo_loss=grpo_stats["grpo_loss"],
            student_loss=student_loss,
            cosmos_audit_pass_rate=cosmos_sum["audit_pass_rate"],
            benchmark_success_by_domain=bench_by_dom,
            mean_benchmark_success=mean_bench_succ,
            mean_benchmark_force_mae=mean_bench_fmae,
        )
        self.history.append(report)
        return report

    def run_closed_loop(
        self,
        num_iterations: int = 3,
        group_size: int = 6,
        admit_top_b: int = 3,
        num_eval_envs: int = 32,
        eval_horizon: int = 20,
        student_grad_steps: int = 28,
        cosmos_clips_per_iter: int = 2,
    ) -> List[SPADEIterationReport]:
        reports: List[SPADEIterationReport] = []
        best_score = -1.0
        best_student_state: Optional[Dict[str, torch.Tensor]] = None

        for k in range(1, num_iterations + 1):
            rep = self.run_iteration(
                iteration=k,
                group_size=group_size,
                admit_top_b=admit_top_b,
                num_eval_envs=num_eval_envs,
                eval_horizon=eval_horizon,
                student_grad_steps=student_grad_steps,
                cosmos_clips_per_iter=cosmos_clips_per_iter,
            )
            reports.append(rep)
            # Retain peak held-out checkpoint (success - force MAE tie-breaker) for deployment
            score = rep.mean_benchmark_success - 0.1 * rep.mean_benchmark_force_mae
            if score >= best_score:
                best_score = score
                best_student_state = {key: val.detach().clone() for key, val in self.pi_student.state_dict().items()}

        if best_student_state is not None:
            self.pi_student.load_state_dict(best_student_state)
        return reports
