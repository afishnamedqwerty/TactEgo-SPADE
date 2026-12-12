"""Tests for Stage 1: HOI Mining, Dual-Path 3D Asset Recovery, EgoPHI/PressureFormer & Fusion."""

from __future__ import annotations

import numpy as np

from tactile_spade.config import load_config
from tactile_spade.stage1 import (
    HOIClipMiner,
    Stage1IngestionPipeline,
    generate_synthetic_egocentric_stream,
)
from tactile_spade.stage1.fusion import apply_contact_hysteresis
from tactile_spade.stage1.models import PressureFormerModel


def test_hoi_miner_rejects_blur_and_heavy_occlusion():
    cfg = load_config()
    miner = HOIClipMiner(cfg.stage1)

    # Blurry uniform frames -> Laplacian variance = 0 -> rejected
    stream_blur = generate_synthetic_egocentric_stream(video_id="blur_vid", num_frames=30)
    stream_blur.frames_rgb[:] = 128
    clips, stats = miner.mine_clips(stream_blur)
    assert len(clips) == 0
    assert stats["rejected_blur"] >= 1

    # Heavy hand occlusion (> 70%) -> rejected
    stream_occ = generate_synthetic_egocentric_stream(video_id="occ_vid", num_frames=30)
    stream_occ.hand_occlusion[:] = 0.88
    clips2, stats2 = miner.mine_clips(stream_occ)
    assert len(clips2) == 0
    assert stats2["rejected_occlusion"] >= 1


def test_dual_path_object_recovery_path_a_and_path_b():
    cfg = load_config()
    pipe = Stage1IngestionPipeline(cfg)

    # Path A: Known articulated bottle cap from asset bank
    s_a = generate_synthetic_egocentric_stream(video_id="path_a", num_frames=24, object_category="bottle_cap", novel_object=False)
    arts_a, _ = pipe.ingest_streams([s_a])
    assert arts_a[0].asset.acquisition_path == "path_a_articulated_retrieval"
    assert arts_a[0].episode.object_is_articulated is True
    assert arts_a[0].episode.object_dof_q is not None
    assert arts_a[0].episode.object_verts_cam.shape == (arts_a[0].episode.T, 2048, 3)

    # Path B: Novel rigid object reconstruction + HaMeR palm-width prior scaling
    s_b = generate_synthetic_egocentric_stream(video_id="path_b", num_frames=24, novel_object=True)
    arts_b, _ = pipe.ingest_streams([s_b])
    assert arts_b[0].asset.acquisition_path == "path_b_novel_reconstruction"
    assert arts_b[0].episode.object_is_articulated is False
    assert arts_b[0].episode.object_verts_cam.shape == (arts_b[0].episode.T, 2048, 3)


def test_pressureformer_left_uv_mirroring_and_contact_hysteresis():
    uv = np.array([[0.2, 0.8], [0.75, 0.3]], dtype=np.float32)
    mir = PressureFormerModel.mirror_left_uv(uv)
    assert np.allclose(mir[:, 0], 1.0 - uv[:, 0])
    assert np.allclose(mir[:, 1], uv[:, 1])

    # Hysteresis: turns on at >= 0.60, stays on while >= 0.35, turns off below 0.35
    probs = np.array([0.20, 0.55, 0.65, 0.45, 0.36, 0.30, 0.50, 0.70], dtype=np.float32)
    active = apply_contact_hysteresis(probs, tau_on=0.60, tau_off=0.35)
    assert active.tolist() == [False, False, True, True, True, False, False, True]
