"""Stage 1: Scalable Egocentric Tactile Ingestion & Dual-Prior Fusion."""

from tactile_spade.stage1.fusion import DualPriorTactileFusion, Stage1GateResult
from tactile_spade.stage1.geometry_recovery import (
    DualPathObjectRecovery,
    FoundationPoseTracker,
    HaMeREstimator,
    MANOCanonicalModel,
)
from tactile_spade.stage1.hoi_miner import HOIClipMiner, MinedHOIClip, RawVideoStream
from tactile_spade.stage1.models import EgoPHIModel, PressureFormerModel
from tactile_spade.stage1.pipeline import Stage1IngestionPipeline, generate_synthetic_egocentric_stream

__all__ = [
    "RawVideoStream",
    "MinedHOIClip",
    "HOIClipMiner",
    "MANOCanonicalModel",
    "HaMeREstimator",
    "DualPathObjectRecovery",
    "FoundationPoseTracker",
    "EgoPHIModel",
    "PressureFormerModel",
    "DualPriorTactileFusion",
    "Stage1GateResult",
    "Stage1IngestionPipeline",
    "generate_synthetic_egocentric_stream",
]
