"""Full End-to-End Integration Test across Stages 1 -> 2 -> 3 -> 4 + All 5 KPI Groups & Roadmap Gates."""

from __future__ import annotations

import json

from tactile_spade.cli import cmd_run_pipeline


def test_full_end_to_end_cli_pipeline(tmp_path):
    out_dir = tmp_path / "e2e_run"
    cmd_run_pipeline(cfg_path=None, output_dir=str(out_dir), iterations=2, num_videos=2)
    json_path = out_dir / "telemetry_dashboard.json"
    md_path = out_dir / "telemetry_dashboard.md"

    assert json_path.exists()
    assert md_path.exists()
    assert (out_dir / "corpus_index.duckdb").exists()
    assert (out_dir / "store" / "human_manifest.parquet").exists()
    assert (out_dir / "store" / "robot_manifest.parquet").exists()
    assert (out_dir / "store" / "cosmos_manifest.parquet").exists()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    # Verify ALL 5 Section 9 KPI groups & Section 8 Phased Roadmap Exit Gates are populated
    assert data["kpi_1_ingestion_retargeting_yield"]["stage1"]["pass_rate"] == 1.0
    assert data["kpi_1_ingestion_retargeting_yield"]["stage2"]["admission_rate"] == 1.0
    assert "mpjpe_mm" in data["kpi_2_tactile_estimation_fidelity"]
    assert "contact_f1" in data["kpi_2_tactile_estimation_fidelity"]
    assert "force_angle_err_deg" in data["kpi_2_tactile_estimation_fidelity"]
    assert len(data["kpi_3_spade_curriculum_health"]) == 2
    assert "clean_sim_vs_cosmos_action_l1_gap" in data["kpi_4_visual_tactile_alignment"]
    assert "micro_slip_recovery_rate" in data["kpi_5_physical_safety_dexterity"]
    assert "fragility_overpressure_viol_rate" in data["kpi_5_physical_safety_dexterity"]
    assert "spade_mean_success" in data["static_dr_comparison"]
    assert len(data["section8_phased_roadmap_gates"]) == 5
