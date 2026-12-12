"""Tactile-SPADE: Scalable Egocentric Vision-to-Force & Closed-Loop Tactile Self-Play."""

from tactile_spade.config import PipelineConfig, load_config
from tactile_spade.contracts import (
    CosmosVisuoTactileClip,
    HumanTactileEpisode,
    VerifiedRobotEpisode,
)

__all__ = [
    "PipelineConfig",
    "load_config",
    "HumanTactileEpisode",
    "VerifiedRobotEpisode",
    "CosmosVisuoTactileClip",
]
