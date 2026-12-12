"""Section 8 & 9: Complete Evaluation Benchmarks — Group 2 Fidelity, Group 4 Sim-vs-Cosmos Gap,
Group 5 Safety & Shear-Recovery, Static DR Baseline Comparator, and Phased Roadmap Exit Gates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

from tactile_spade.config import PipelineConfig
from tactile_spade.eval.metrics import (
    TactileEstimationFidelityKPIs,
    compute_tactile_estimation_fidelity,
)
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel
from tactile_spade.stage3.pipeline import Stage3CosmosPipeline
from tactile_spade.stage4.canonical_envs import CANONICAL_BENCHMARK_ENVS, FragilePinchEnv
from tactile_spade.stage4.designer import evaluate_policy_on_env
from tactile_spade.stage4.env_contract import TactileGroundTruth
from tactile_spade.stage4.policies import PrivilegedHintedPolicy, TactileStudentPolicy


@dataclass
class PhysicalSafetyDexterityKPIs:
    heldout_task_success_rate: float
    fragility_overpressure_viol_rate: float
    unplanned_slip_drop_rate: float
    micro_slip_recovery_rate: float


@dataclass
class VisualTactileGapKPIs:
    clean_sim_vs_cosmos_action_l1_gap: float
    clean_sim_vs_cosmos_force_mae_gap_n: float
    num_clips_evaluated: int


@dataclass
class StaticDRComparisonResult:
    spade_mean_success: float
    static_dr_mean_success: float
    absolute_gain: float
    spade_by_domain: Dict[str, float]
    static_dr_by_domain: Dict[str, float]


@dataclass
class PhaseGateStatus:
    phase: str
    passed: bool
    metrics: Dict[str, float]
    criteria: str


@torch.no_grad()
def evaluate_tactile_fidelity_suite(
    cfg: PipelineConfig,
    robot: RobotHandURDFModel,
    pi_student: TactileStudentPolicy,
    num_envs: int = 16,
    horizon: int = 16,
    device: str | None = None,
) -> Tuple[TactileEstimationFidelityKPIs, float]:
    """Evaluate Group 2 Tactile Estimation Fidelity KPIs across all 5 held-out tactile domains."""
    dev = torch.device(device or next(pi_student.parameters()).device)
    pi_student.eval()

    pq_l, gq_l, pjp_l, gjp_l = [], [], [], []
    pp_l, gp_l, pcm_l, gcm_l = [], [], [], []
    pcp_l, gcp_l, pf_l, gf_l, pw_l, gw_l = [], [], [], [], [], []

    for env_cls in CANONICAL_BENCHMARK_ENVS.values():
        env = env_cls(cfg=cfg, robot=robot, num_envs=num_envs, episode_len=horizon + 4, device=str(dev))
        obs, hint = env.reset(torch.arange(num_envs, device=dev))
        for _ in range(horizon):
            out = pi_student(obs)
            next_obs, next_hint, _, _, _, _ = env.step(out.action, out.to_tactile_pred_dict())
            gt = hint.gt_tactile

            # Compute 3D joint/link positions via vectorized FK for MPJPE (mm)
            p_links, _, _ = robot.forward_kinematics_torch(out.pred_q_next)
            g_links, _, _ = robot.forward_kinematics_torch(next_hint.gt_tactile.robot_q)

            pq_l.append(out.pred_q_next.cpu().numpy())
            gq_l.append(next_hint.gt_tactile.robot_q.cpu().numpy())
            pjp_l.append(p_links.cpu().numpy())
            gjp_l.append(g_links.cpu().numpy())
            pp_l.append(out.pred_pressure.cpu().numpy())
            gp_l.append(gt.pressure_map.cpu().numpy())
            pcm_l.append((torch.sigmoid(out.pred_contact_logits) > 0.5).cpu().numpy())
            gcm_l.append(gt.contact_mask.cpu().numpy())
            pcp_l.append(out.pred_contacts_3d.cpu().numpy())
            gcp_l.append(gt.contact_points_3d.cpu().numpy())
            pf_l.append(out.pred_forces_3d.cpu().numpy())
            gf_l.append(gt.contact_forces_3d.cpu().numpy())

            pred_net_f = out.pred_forces_3d.sum(dim=1)
            pred_w6 = torch.cat([pred_net_f, torch.zeros_like(pred_net_f)], dim=-1)
            pw_l.append(pred_w6.cpu().numpy())
            gw_l.append(gt.object_wrench_6d.cpu().numpy())

            obs, hint = next_obs, next_hint

    pred_p_all = np.concatenate(pp_l, axis=0)
    gt_p_all = np.concatenate(gp_l, axis=0)
    pred_f_all = np.concatenate(pf_l, axis=0)
    gt_f_all = np.concatenate(gf_l, axis=0)

    kpis = compute_tactile_estimation_fidelity(
        pred_q=np.concatenate(pq_l, axis=0),
        gt_q=np.concatenate(gq_l, axis=0),
        pred_joint_pos=np.concatenate(pjp_l, axis=0),
        gt_joint_pos=np.concatenate(gjp_l, axis=0),
        pred_pressure_pa=pred_p_all,
        gt_pressure_pa=gt_p_all,
        pred_contact_mask=np.concatenate(pcm_l, axis=0),
        gt_contact_mask=np.concatenate(gcm_l, axis=0),
        pred_contact_pts=np.concatenate(pcp_l, axis=0),
        gt_contact_pts=np.concatenate(gcp_l, axis=0),
        pred_forces_3d=pred_f_all,
        gt_forces_3d=gt_f_all,
        pred_wrench_6d=np.concatenate(pw_l, axis=0),
        gt_wrench_6d=np.concatenate(gw_l, axis=0),
    )

    # Relative online 3D force/pressure estimation MAE (%) for Section 8 Phase 4 gate (<= 15%)
    gt_f_scale = max(float(np.mean(np.linalg.norm(gt_f_all, axis=-1)[np.linalg.norm(gt_f_all, axis=-1) > 0.05])), 0.5)
    rel_force_mae_pct = 100.0 * (kpis.force_mag_mae_n / gt_f_scale)
    return kpis, float(rel_force_mae_pct)


@torch.no_grad()
def evaluate_visual_tactile_policy_gap(
    pi_student: TactileStudentPolicy,
    stage3: Stage3CosmosPipeline,
) -> VisualTactileGapKPIs:
    """Section 9.4: Measure visuomotor policy prediction gap between clean sim RGB vs. Cosmos photorealistic RGB."""
    if not stage3.visuomotor_buffer:
        return VisualTactileGapKPIs(0.0, 0.0, 0)

    dev = next(pi_student.parameters()).device
    pi_student.eval()
    act_gaps: List[float] = []
    force_gaps: List[float] = []

    for clip, ep in stage3.visuomotor_buffer[:4]:
        control = stage3.exporter.render_control_streams(
            ep,
            height=clip.photoreal_rgb.shape[1],
            width=clip.photoreal_rgb.shape[2],
            max_frames=clip.T,
        )
        T = min(clip.T, ep.T)
        q_t = torch.from_numpy(ep.q[:T]).to(dev, dtype=torch.float32)
        qd_t = torch.from_numpy(ep.qd[:T]).to(dev, dtype=torch.float32)
        proprio = torch.cat([q_t, qd_t, torch.zeros_like(q_t)], dim=-1)
        vis_feat = torch.zeros((T, 10), device=dev, dtype=torch.float32)
        tac_p = torch.from_numpy(ep.taxel_pressure_pa[:T]).to(dev, dtype=torch.float32)

        sim_rgb = torch.from_numpy(control.rgb_sim[:T]).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0
        cos_rgb = torch.from_numpy(clip.photoreal_rgb[:T]).permute(0, 3, 1, 2).to(dev, dtype=torch.float32) / 255.0

        out_sim = pi_student({"visual_feat": vis_feat, "proprio": proprio, "tactile_pressure": tac_p, "rgb_image": sim_rgb})
        out_cos = pi_student({"visual_feat": vis_feat, "proprio": proprio, "tactile_pressure": tac_p, "rgb_image": cos_rgb})

        act_gaps.append(float(torch.abs(out_sim.action - out_cos.action).mean().item()))
        force_gaps.append(float(torch.abs(out_sim.pred_forces_3d - out_cos.pred_forces_3d).mean().item()))

    return VisualTactileGapKPIs(
        clean_sim_vs_cosmos_action_l1_gap=float(np.mean(act_gaps)),
        clean_sim_vs_cosmos_force_mae_gap_n=float(np.mean(force_gaps)),
        num_clips_evaluated=len(act_gaps),
    )


@torch.no_grad()
def evaluate_physical_safety_and_dexterity(
    cfg: PipelineConfig,
    robot: RobotHandURDFModel,
    pi_student: TactileStudentPolicy,
    num_envs: int = 24,
    horizon: int = 22,
    device: str | None = None,
) -> PhysicalSafetyDexterityKPIs:
    """Section 9.5: Fragility overpressure violation rate, unplanned slip/drop rate under external
    shear perturbation, and micro-slip recovery success rate across all 5 held-out tactile domains.
    """
    dev = torch.device(device or next(pi_student.parameters()).device)
    pi_student.eval()

    succ_rates, frag_rates, slip_drop_rates, recovery_rates = [], [], [], []
    perturb_step = horizon // 2

    for env_cls in CANONICAL_BENCHMARK_ENVS.values():
        env = env_cls(cfg=cfg, robot=robot, num_envs=num_envs, episode_len=horizon + 4, device=str(dev))
        obs, _ = env.reset(torch.arange(num_envs, device=dev))

        ever_frag = torch.zeros((num_envs,), device=dev, dtype=torch.bool)
        ever_succ = torch.zeros((num_envs,), device=dev, dtype=torch.bool)
        slipped_at_perturb = torch.zeros((num_envs,), device=dev, dtype=torch.bool)
        dropped_after = torch.zeros((num_envs,), device=dev, dtype=torch.bool)
        recovered_after = torch.zeros((num_envs,), device=dev, dtype=torch.bool)

        for t in range(horizon):
            if t == perturb_step:
                # Apply controlled 1.2 N external tangential shear perturbation to induce micro-slip
                shear = torch.zeros((num_envs, 3), device=dev, dtype=torch.float32)
                shear[:, 2] = 1.2
                env.apply_external_shear_perturbation(shear)

            out = pi_student(obs)
            obs, _, _, _, _, metrics = env.step(out.action, out.to_tactile_pred_dict())
            ever_frag |= metrics["fragile_viol"] > 0.5
            ever_succ |= metrics["task_succ"] > 0.5

            if t == perturb_step:
                slipped_at_perturb = metrics["slip_err"] > 0.0005
            elif t > perturb_step:
                dropped_after |= env.obj_pos[:, 2] <= 0.105
                recovered_after |= (metrics["task_succ"] > 0.5) & (metrics["slip_err"] < 0.01)

        succ_rates.append(float(ever_succ.float().mean().item()))
        frag_rates.append(float(ever_frag.float().mean().item()))
        slip_drop_rates.append(float(dropped_after.float().mean().item()))
        if slipped_at_perturb.any():
            rec = float((recovered_after & slipped_at_perturb).float().sum().item() / slipped_at_perturb.float().sum().item())
        else:
            rec = float(ever_succ.float().mean().item())
        recovery_rates.append(rec)

    return PhysicalSafetyDexterityKPIs(
        heldout_task_success_rate=float(np.mean(succ_rates)),
        fragility_overpressure_viol_rate=float(np.mean(frag_rates)),
        unplanned_slip_drop_rate=float(np.mean(slip_drop_rates)),
        micro_slip_recovery_rate=float(np.mean(recovery_rates)),
    )


def evaluate_spade_vs_static_dr(
    cfg: PipelineConfig,
    robot: RobotHandURDFModel,
    pi_student_spade: TactileStudentPolicy,
    pi_hint: PrivilegedHintedPolicy,
    num_envs: int = 24,
    horizon: int = 20,
    static_grad_steps: int = 45,
) -> StaticDRComparisonResult:
    """Section 8 Phase 3 Comparator: Trains a non-adaptive Static Domain Randomization (DR) baseline
    on a single fixed domain (FragilePinchEnv only) and compares against Tactile-SPADE across all 5
    held-out tactile domains.
    """
    dev = next(pi_student_spade.parameters()).device
    static_student = TactileStudentPolicy(
        num_dof=robot.num_dof,
        num_taxels=robot.taxels.num_taxels,
        max_contacts=cfg.robot.max_contacts,
    ).to(dev)
    opt = torch.optim.Adam(static_student.parameters(), lr=2.5e-3)

    # Collect static DR demonstrations ONLY on a single static lift domain (no SPADE curriculum!)
    static_env = FragilePinchEnv(cfg=cfg, robot=robot, num_envs=num_envs, episode_len=horizon + 4, device=str(dev))
    obs, hint = static_env.reset(torch.arange(num_envs, device=dev))
    vis_l, prop_l, tac_l, act_l, qn_l = [], [], [], [], []
    gt_q, gt_p, gt_cm, gt_cp, gt_cf, gt_w, gt_s = [], [], [], [], [], [], []

    with torch.no_grad():
        for _ in range(horizon):
            oracle_out = pi_hint(obs, hint, deterministic=True)
            next_obs, next_hint, _, _, _, _ = static_env.step(oracle_out.action, oracle_out.to_tactile_pred_dict())
            vis_l.append(obs["visual_feat"])
            prop_l.append(obs["proprio"])
            tac_l.append(obs["tactile_pressure"])
            act_l.append(oracle_out.action)
            qn_l.append(next_hint.gt_tactile.robot_q)
            gt = hint.gt_tactile
            gt_q.append(gt.robot_q)
            gt_p.append(gt.pressure_map)
            gt_cm.append(gt.contact_mask)
            gt_cp.append(gt.contact_points_3d)
            gt_cf.append(gt.contact_forces_3d)
            gt_w.append(gt.object_wrench_6d)
            gt_s.append(gt.slip_velocity)
            obs, hint = next_obs, next_hint

    V_all = torch.cat(vis_l, dim=0)
    P_all = torch.cat(prop_l, dim=0)
    T_all = torch.cat(tac_l, dim=0)
    A_all = torch.cat(act_l, dim=0)
    QN_all = torch.cat(qn_l, dim=0)
    GT_all = TactileGroundTruth(
        robot_q=torch.cat(gt_q, dim=0),
        pressure_map=torch.cat(gt_p, dim=0),
        contact_mask=torch.cat(gt_cm, dim=0),
        contact_points_3d=torch.cat(gt_cp, dim=0),
        contact_forces_3d=torch.cat(gt_cf, dim=0),
        object_wrench_6d=torch.cat(gt_w, dim=0),
        slip_velocity=torch.cat(gt_s, dim=0),
    )

    N = V_all.shape[0]
    for _ in range(static_grad_steps):
        idx = torch.randint(0, N, (min(96, N),), device=dev)
        loss, _ = static_student.compute_multitask_loss(
            obs={"visual_feat": V_all[idx], "proprio": P_all[idx], "tactile_pressure": T_all[idx]},
            target_action=A_all[idx],
            gt=TactileGroundTruth(
                robot_q=GT_all.robot_q[idx],
                pressure_map=GT_all.pressure_map[idx],
                contact_mask=GT_all.contact_mask[idx],
                contact_points_3d=GT_all.contact_points_3d[idx],
                contact_forces_3d=GT_all.contact_forces_3d[idx],
                object_wrench_6d=GT_all.object_wrench_6d[idx],
                slip_velocity=GT_all.slip_velocity[idx],
            ),
            q_next_gt=QN_all[idx],
            weights=cfg.stage4.student_loss_weights,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    spade_dom, dr_dom = {}, {}
    for name, cls in CANONICAL_BENCHMARK_ENVS.items():
        env = cls(cfg=cfg, robot=robot, num_envs=num_envs, episode_len=horizon + 4, device=str(dev))
        _, _, st_spade = evaluate_policy_on_env(env, pi_student_spade, is_hinted=False, horizon=horizon)
        _, _, st_dr = evaluate_policy_on_env(env, static_student, is_hinted=False, horizon=horizon)
        spade_dom[name] = st_spade["task_success_rate"]
        dr_dom[name] = st_dr["task_success_rate"]

    spade_mean = float(np.mean(list(spade_dom.values())))
    dr_mean = float(np.mean(list(dr_dom.values())))
    return StaticDRComparisonResult(
        spade_mean_success=spade_mean,
        static_dr_mean_success=dr_mean,
        absolute_gain=spade_mean - dr_mean,
        spade_by_domain=spade_dom,
        static_dr_by_domain=dr_dom,
    )


class PhasedRoadmapGateEvaluator:
    """Section 8: Quantitative Go / No-Go Exit Gate Evaluator across Phases 0 through 4."""

    @staticmethod
    def evaluate_all_phases(
        sim_steps_per_sec: float,
        hydroelastic_emd: float,
        stage2_admission_rate: float,
        cosmos_audit_pass_rate: float,
        contact_f1: float,
        ed_compile_pass_rate: float,
        spade_vs_dr_gain: float,
        safety: PhysicalSafetyDexterityKPIs,
        rel_force_mae_pct: float,
    ) -> List[PhaseGateStatus]:
        p0 = PhaseGateStatus(
            phase="Phase 0: Core Contracts & Sim Foundation",
            passed=(sim_steps_per_sec >= 40000.0 and hydroelastic_emd <= 0.08),
            metrics={"sim_steps_per_sec": sim_steps_per_sec, "hydroelastic_emd": hydroelastic_emd},
            criteria="sim >= 40,000 steps/s AND Drake Hydroelastic EMD <= 8%",
        )
        p1 = PhaseGateStatus(
            phase="Phase 1: Stage 1 & 2 Ingestion + Retargeting Factory",
            passed=(stage2_admission_rate >= 0.35),
            metrics={"stage2_admission_rate": stage2_admission_rate},
            criteria="GPU replay admission rate >= 35% (<= 1.5 cm / 10 deg drift)",
        )
        p2 = PhaseGateStatus(
            phase="Phase 2: Async Cosmos Visual-Tactile Bridge",
            passed=(cosmos_audit_pass_rate >= 0.80 and contact_f1 >= 0.70),
            metrics={"cosmos_audit_pass_rate": cosmos_audit_pass_rate, "contact_f1": contact_f1},
            criteria="Cosmos audit pass >= 80% (IoU>=0.90, Reason>=0.85) AND Contact F1 >= 0.70",
        )
        p3 = PhaseGateStatus(
            phase="Phase 3: Tactile-SPADE Closed-Loop MVP",
            passed=(ed_compile_pass_rate >= 0.75 and spade_vs_dr_gain >= 0.25),
            metrics={"ed_compile_pass_rate": ed_compile_pass_rate, "spade_vs_dr_gain": spade_vs_dr_gain},
            criteria="ED compile/physics/obs pass >= 75% AND >= +25% gain vs Static DR on 5 domains",
        )
        p4 = PhaseGateStatus(
            phase="Phase 4: Scale-Out & Sim-to-Real Safety Readiness",
            passed=(
                safety.heldout_task_success_rate >= 0.80
                and safety.fragility_overpressure_viol_rate <= 0.05
                and rel_force_mae_pct <= 15.0
            ),
            metrics={
                "heldout_success": safety.heldout_task_success_rate,
                "fragility_viol_rate": safety.fragility_overpressure_viol_rate,
                "rel_force_mae_pct": rel_force_mae_pct,
            },
            criteria="Success >= 80%, fragility violations <= 5%, online 3D force MAE <= 15%",
        )
        return [p0, p1, p2, p3, p4]
