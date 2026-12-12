"""Stage 3: Tactile Corpus Indexing (C) & Decoupled Generative Synthesis (NVIDIA Cosmos)."""

from tactile_spade.stage3.control_exporter import MultiChannelControlExporter, MultiChannelControlStream
from tactile_spade.stage3.corpus_index import (
    FEIX_33_GRASP_TAXONOMY,
    CorpusEntry,
    TactileCorpusIndex,
    classify_feix_grasp,
    compute_multimodal_embedding,
)
from tactile_spade.stage3.cosmos_bridge import (
    CosmosPredict25CounterfactualGenerator,
    CosmosTransfer25Client,
    CounterfactualDomainSpec,
)
from tactile_spade.stage3.hallucination_audit import CosmosAuditResult, CosmosHallucinationAuditor
from tactile_spade.stage3.pipeline import Stage3CosmosPipeline, Stage3SynthesisRecord

__all__ = [
    "FEIX_33_GRASP_TAXONOMY",
    "CorpusEntry",
    "TactileCorpusIndex",
    "classify_feix_grasp",
    "compute_multimodal_embedding",
    "MultiChannelControlStream",
    "MultiChannelControlExporter",
    "CounterfactualDomainSpec",
    "CosmosPredict25CounterfactualGenerator",
    "CosmosTransfer25Client",
    "CosmosAuditResult",
    "CosmosHallucinationAuditor",
    "Stage3SynthesisRecord",
    "Stage3CosmosPipeline",
]
