"""CLI entrypoint for Tactile-SPADE end-to-end execution, calibration, GPU benchmarking, and roadmap audit."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import torch

from tactile_spade.config import load_config
from tactile_spade.eval import (
    PhasedRoadmapGateEvaluator,
    TelemetryDashboard,
    evaluate_physical_safety_and_dexterity,
    evaluate_spade_vs_static_dr,
    evaluate_tactile_fidelity_suite,
    evaluate_visual_tactile_policy_gap,
)
from tactile_spade.stage1 import Stage1IngestionPipeline, generate_synthetic_egocentric_stream
from tactile_spade.stage2 import DrakeHydroelasticCalibrationHarness, Stage2RetargetingPipeline
from tactile_spade.stage3 import Stage3CosmosPipeline
from tactile_spade.stage4 import FragilePinchEnv, TactileSPADEOrchestrator
from tactile_spade.storage import TactileZarrParquetStore


def benchmark_gpu_sim_throughput(cfg, robot, num_envs: int = 4096, steps: int = 20) -> float:
    device = cfg.resolve_device()
    env = FragilePinchEnv(cfg=cfg, robot=robot, num_envs=num_envs, episode_len=steps + 5, device=device)
    env.reset(torch.arange(num_envs, device=device))
    act = torch.zeros((num_envs, robot.num_dof), device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(act, {})
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return float((num_envs * steps) / max(elapsed, 1e-6))


def cmd_calibrate(cfg_path: str | None) -> None:
    cfg = load_config(cfg_path)
    s2 = Stage2RetargetingPipeline(cfg)
    calib = DrakeHydroelasticCalibrationHarness(s2.robot, cfg.simulator.compliant_tactile).run_calibration()
    print(f"Drake Hydroelastic Calibration ({calib.num_canonical_grasps} canonical grasps):")
    print(f"  E_eff={calib.fitted_youngs_eff:.1f} Pa/m^(3/2), alpha_d={calib.fitted_damping_alpha:.3f}, k_t={calib.fitted_shear_kt:.1f}")
    print(f"  mean_EMD={calib.mean_relative_emd:.4f}, max_EMD={calib.max_relative_emd:.4f}, passed_gate={calib.passed_gate}")


def cmd_bench_sim(cfg_path: str | None, num_envs: int = 4096, steps: int = 25) -> None:
    cfg = load_config(cfg_path)
    s2 = Stage2RetargetingPipeline(cfg)
    device = cfg.resolve_device()
    sps = benchmark_gpu_sim_throughput(cfg, s2.robot, num_envs=num_envs, steps=steps)
    print(f"GPU Compliant SDF Tactile Sim Benchmark ({device}, {num_envs} envs x {steps} steps):")
    print(f"  Throughput: {sps:,.0f} env-steps/sec")


def cmd_run_pipeline(
    cfg_path: str | None,
    output_dir: str,
    iterations: int,
    num_videos: int,
) -> TelemetryDashboard:
    cfg = load_config(cfg_path)
    out = Path(output_dir)
    store = TactileZarrParquetStore(out / "store")
    dash = TelemetryDashboard()

    # Stage 1: Ego-Tactile Ingestion & Dual-Prior Fusion
    s1 = Stage1IngestionPipeline(cfg, store=store)
    cats = ["paper_cup", "bottle_cap", "rotary_knob", "box"]
    streams = [
        generate_synthetic_egocentric_stream(
            video_id=f"ego_clip_{i:03d}",
            num_frames=36,
            object_category=cats[i % len(cats)],
            novel_object=(i % 2 == 1),
            seed=cfg.seed + i,
        )
        for i in range(num_videos)
    ]
    arts1, sum1 = s1.ingest_streams(streams)
    dash.record_stage1(sum1)

    # Phase 0 Calibration & Vectorized GPU Sim Throughput Benchmark + Stage 2 Retargeting
    s2 = Stage2RetargetingPipeline(cfg, store=store)
    calib = DrakeHydroelasticCalibrationHarness(s2.robot, cfg.simulator.compliant_tactile).run_calibration()
    sim_sps = benchmark_gpu_sim_throughput(cfg, s2.robot, num_envs=2048, steps=15)
    dash.record_calibration(calib.mean_relative_emd, calib.passed_gate, steps_per_sec=sim_sps)

    passed_s1 = [(a.episode, a.asset.sdf) for a in arts1 if a.gate.passed]
    arts2, sum2 = s2.process_batch(passed_s1, max_hypotheses=3)
    dash.record_stage2(sum2)

    # Stage 3: Tactile Corpus Indexing & Async Cosmos Visual-Tactile Synthesis
    s3 = Stage3CosmosPipeline(cfg, s2.robot, store=store, db_path=out / "corpus_index.duckdb")
    verified_eps = [a.episode for a in arts2 if a.gate.passed]
    s3.index_episodes(verified_eps)
    for ep in verified_eps:
        s3.enqueue_for_synthesis(ep, regret_priority=0.5)
    _, sum3 = s3.drain_synthesis_queue(max_items=max(2, len(verified_eps)), max_frames=12)

    # Stage 4: Tactile-Native SPADE Closed-Loop Co-Evolution (3 Async Decoupled Pools)
    orch = TactileSPADEOrchestrator(cfg, s2.robot, s3)
    reports = orch.run_closed_loop(
        num_iterations=iterations,
        group_size=8,
        admit_top_b=4,
        num_eval_envs=32,
        eval_horizon=20,
        student_grad_steps=56,
        cosmos_clips_per_iter=2,
    )
    dash.record_spade_iterations(reports)

    # Section 9 KPI 2 (Tactile Estimation Fidelity), KPI 4 (Sim-vs-Cosmos Gap), KPI 5 (Safety/Shear Recovery)
    fidelity_kpis, rel_force_mae_pct = evaluate_tactile_fidelity_suite(cfg, s2.robot, orch.pi_student, num_envs=16, horizon=16)
    dash.record_tactile_fidelity(fidelity_kpis, rel_force_mae_pct=rel_force_mae_pct)

    vis_gap = evaluate_visual_tactile_policy_gap(orch.pi_student, s3)
    dash.record_stage3(sum3, policy_gap=vis_gap)

    safety_kpis = evaluate_physical_safety_and_dexterity(cfg, s2.robot, orch.pi_student, num_envs=20, horizon=20)
    dash.record_safety_dexterity(safety_kpis)

    # Section 8 Phase 3 Static DR Comparator & Complete Phased Roadmap Gates (Phases 0-4)
    dr_comp = evaluate_spade_vs_static_dr(cfg, s2.robot, orch.pi_student, orch.pi_hint, num_envs=20, horizon=20)
    dash.record_static_dr_comparison(dr_comp)

    mean_compile = float(np.mean([r.compile_pass_rate for r in reports])) if reports else 0.0
    gates = PhasedRoadmapGateEvaluator.evaluate_all_phases(
        sim_steps_per_sec=sim_sps,
        hydroelastic_emd=calib.mean_relative_emd,
        stage2_admission_rate=sum2.get("admission_rate", 0.0),
        cosmos_audit_pass_rate=sum3.get("audit_pass_rate", 0.0),
        contact_f1=fidelity_kpis.contact_f1,
        ed_compile_pass_rate=mean_compile,
        spade_vs_dr_gain=dr_comp.absolute_gain,
        safety=safety_kpis,
        rel_force_mae_pct=rel_force_mae_pct,
    )
    dash.record_roadmap_gates(gates)

    s3.shutdown()

    json_path = dash.export_json(out / "telemetry_dashboard.json")
    md_path = out / "telemetry_dashboard.md"
    md_path.write_text(dash.render_markdown(), encoding="utf-8")
    print(dash.render_markdown())
    print(f"Artifacts saved to: {json_path} and {md_path}")
    return dash


def main() -> None:
    parser = argparse.ArgumentParser(prog="tactile-spade", description="Tactile-SPADE Pipeline CLI")
    parser.add_argument("--config", type=str, default=None, help="Path to PipelineConfig YAML")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("calibrate", help="Run Drake Hydroelastic calibration harness (50 canonical grasps)")

    p_bench = sub.add_parser("bench-sim", help="Benchmark GPU Compliant SDF Tactile simulation throughput")
    p_bench.add_argument("--num-envs", type=int, default=4096)
    p_bench.add_argument("--steps", type=int, default=25)

    p_run = sub.add_parser("run-pipeline", help="Run full 4-stage closed-loop Tactile-SPADE pipeline & roadmap audit")
    p_run.add_argument("--output-dir", type=str, default="data/demo_run")
    p_run.add_argument("--iterations", type=int, default=3)
    p_run.add_argument("--num-videos", type=int, default=2)

    p_v2 = sub.add_parser("run-v2", help="Run Tactile-SPADE v2.0 (Humanoid, Multi-Physics, OpenUSD/MJCF/Drake, SASH/AMP, CBF, Real2Sim)")
    p_v2.add_argument("--output-dir", type=str, default="data/v2_demo")

    p_check = sub.add_parser("check-integrations", help="Audit all core & third-party SDK/endpoint/checkpoint integrations")
    p_check.add_argument("--integrations-config", type=str, default=None, help="Path to configs/integrations.yaml")

    args = parser.parse_args()
    if args.command == "calibrate":
        cmd_calibrate(args.config)
    elif args.command == "bench-sim":
        cmd_bench_sim(args.config, num_envs=args.num_envs, steps=args.steps)
    elif args.command == "run-pipeline":
        cmd_run_pipeline(args.config, args.output_dir, args.iterations, args.num_videos)
    elif args.command == "check-integrations":
        from tactile_spade.v2 import load_integrations_config, probe_all_integrations, render_integration_probe_table

        icfg = load_integrations_config(args.integrations_config)
        items = probe_all_integrations(icfg)
        print(render_integration_probe_table(items))
    elif args.command == "run-v2":
        from tactile_spade.v2 import TactileSPADEV2Orchestrator

        orch = TactileSPADEV2Orchestrator()
        rep = orch.run_full_v2_demonstration(args.output_dir)
        print(f"Tactile-SPADE v2.0 Complete -> {args.output_dir}/v2_architecture_report.json")
        for d in rep.domains:
            print(
                f"  [{d.domain_key}] sim2sim={d.sim2sim_passed} (pos_diff={d.sim2sim_pos_diff_m*1000:.2f}mm, "
                f"drake_emd={d.drake_pressure_emd:.4f}) | SASH steps={d.long_horizon_steps_completed} "
                f"| AMP={d.mean_amp_style_reward:.2f} | CBF hits={d.cbf_interventions} "
                f"| VLA/WAM loss {d.vla_wam_loss_start:.3f}->{d.vla_wam_loss_end:.3f}"
            )
        print(
            f"  Whole-Body ZMP Balanced={rep.whole_body_zmp_balanced} (bimanual wrench err={rep.bimanual_wrench_err_n:.3f}N) | "
            f"Surgical RCM dev={rep.surgical_rcm_dev_mm:.3f}mm (safe={rep.surgical_tissue_safe}) | "
            f"Real2Sim fitted mu={rep.real2sim_fitted_mu:.3f}, E={rep.real2sim_fitted_youngs_pa:.0f}Pa"
        )


if __name__ == "__main__":
    main()
