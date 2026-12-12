"""Tests for Stage 3: Multimodal Corpus Index (DuckDB + Vector), Cosmos-Transfer 2.5 & Hallucination Audit."""

from __future__ import annotations

from tactile_spade.config import load_config
from tactile_spade.stage1 import Stage1IngestionPipeline, generate_synthetic_egocentric_stream
from tactile_spade.stage2 import Stage2RetargetingPipeline
from tactile_spade.stage3 import FEIX_33_GRASP_TAXONOMY, Stage3CosmosPipeline
from tactile_spade.storage import TactileZarrParquetStore


def test_stage3_corpus_index_and_cosmos_synthesis_audit(tmp_path):
    cfg = load_config()
    store = TactileZarrParquetStore(tmp_path / "store")
    s1 = Stage1IngestionPipeline(cfg, store=store)
    s2 = Stage2RetargetingPipeline(cfg, store=store)

    stream = generate_synthetic_egocentric_stream(num_frames=24, object_category="paper_cup")
    arts1, _ = s1.ingest_streams([stream])
    arts2, _ = s2.process_batch([(arts1[0].episode, arts1[0].asset.sdf)], max_hypotheses=2)
    ep = arts2[0].episode

    assert len(FEIX_33_GRASP_TAXONOMY) == 33
    s3 = Stage3CosmosPipeline(cfg, s2.robot, store=store, db_path=tmp_path / "corpus.duckdb")
    count = s3.index_episodes([ep])
    assert count == 1

    # Structured SQL query + multimodal vector similarity query
    rows = s3.corpus_index.query_by_physics(min_mu=0.1, max_mu=1.0)
    assert len(rows) == 1
    assert rows[0]["episode_id"] == ep.episode_id
    seed = s3.corpus_index.sample_seed()
    assert seed is not None
    sims = s3.corpus_index.query_similar(seed.embedding, top_k=1)
    assert sims[0][1] > 0.99

    # Check ControlNet JSON spec matches Section 5.2 weights
    spec = s3.exporter.build_controlnet_spec(ep.episode_id, prompt="test prompt")
    assert spec["controlnet_specs"]["depth"]["control_weight"] == 0.85
    assert spec["controlnet_specs"]["segmentation"]["control_weight"] == 0.90
    assert spec["controlnet_specs"]["edge"]["control_weight"] == 0.70
    assert spec["controlnet_specs"]["vis_blur"]["control_weight"] == 0.25

    # Geometry-locked synthesis must PASS dual audit (Mask IoU >= 0.90, Cosmos-Reason2 >= 0.85)
    s3.enqueue_for_synthesis(ep, regret_priority=0.55)
    recs, summary = s3.drain_synthesis_queue(max_items=2, height=96, width=128, max_frames=12)
    assert len(recs) == 1
    assert recs[0].audit.passed, f"Clean Cosmos clip failed audit: {recs[0].audit}"
    assert recs[0].audit.mask_iou_score >= 0.90
    assert recs[0].audit.cosmos_reason_score >= 0.85
    assert summary["audit_pass_rate"] == 1.0
    assert len(s3.visuomotor_buffer) == 1

    # Hallucinated clip (drifted silhouette) MUST BE REJECTED by auditor!
    bad_rec = s3.process_episode(ep, height=96, width=128, max_frames=10, inject_hallucination=True)
    assert not bad_rec.audit.passed
    assert bad_rec.audit.mask_iou_score < 0.50
