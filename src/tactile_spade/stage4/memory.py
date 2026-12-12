"""Stage 4.4: Environment Memory (M) — Embeddings, Cosine Deduplication, Failure Dossiers & Diversity."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class EnvironmentDossier:
    env_id: str
    iteration: int
    env_name: str
    domain_family: str
    source_code: str
    scene_spec: Dict[str, object]
    embedding: np.ndarray
    r_hint: float
    r_student: float
    regret: float
    tac_err_excess: float
    ed_reward: float
    feasible: bool
    observability_r2: float
    admitted: bool
    tactile_tags: List[str] = field(default_factory=list)


def embed_environment(scene_spec: Dict[str, object], source_code: str) -> np.ndarray:
    """Embed environment via physics parameter vector + tactile taxonomy + code structure hash (24-D unit vector)."""
    dr = scene_spec.get("domain_randomization", {})
    if not isinstance(dr, dict):
        dr = {}

    def _mid(key: str, default: float, scale: float) -> float:
        val = dr.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return float(0.5 * (float(val[0]) + float(val[1]))) / scale
        return default / scale

    phys = np.array(
        [
            _mid("mass_kg", 0.2, 0.5),
            _mid("mu_static", 0.5, 1.0),
            _mid("stiffness_eff", 1.8e5, 3.0e5),
            float(scene_spec.get("fragility_ceiling_pa", 25000.0)) / 40000.0,
            float(scene_spec.get("v_slip_max", 0.025)) / 0.05,
            float(scene_spec.get("visual_occlusion", 0.2)),
            float(scene_spec.get("detent_torque_nm", 0.0)) / 0.3,
            1.0 if scene_spec.get("task_type") == "articulated_detent" else 0.0,
        ],
        dtype=np.float32,
    )

    tag_vocab = [
        "fragile-pinch", "precision-shear", "blind-regrasp",
        "articulated-detent", "in-hand-gait", "deformable-compliance",
        "low-light", "wet-surface",
    ]
    tags = set(scene_spec.get("tactile_taxonomy_tags", []))  # type: ignore[arg-type]
    tag_vec = np.array([1.0 if t in tags else 0.0 for t in tag_vocab], dtype=np.float32)

    # Lightweight structural code signature (8-D)
    code_vec = np.zeros(8, dtype=np.float32)
    for i, ch in enumerate(source_code[:512]):
        code_vec[i % 8] += (ord(ch) % 31) / 31.0
    code_vec /= max(float(np.linalg.norm(code_vec)), 1e-6)

    emb = np.concatenate([phys, tag_vec, code_vec * 0.5], axis=0)
    return (emb / max(float(np.linalg.norm(emb)), 1e-6)).astype(np.float32)


class EnvironmentMemory:
    """Stores SPADE environment history, computes deduplication similarity, retrieves high-regret
    failure dossiers, and measures curriculum diversity entropy.
    """

    def __init__(self) -> None:
        self.dossiers: List[EnvironmentDossier] = []

    def __len__(self) -> int:
        return len(self.dossiers)

    def max_cosine_similarity(self, embedding: np.ndarray) -> float:
        """Compute max_{e' in M} Sim(e_i, e') for Section 6.4 memory deduplication penalty."""
        if not self.dossiers:
            return 0.0
        e = embedding / max(float(np.linalg.norm(embedding)), 1e-6)
        return float(max(float(np.dot(e, d.embedding)) for d in self.dossiers))

    def add(self, dossier: EnvironmentDossier) -> None:
        self.dossiers.append(dossier)

    def retrieve_top_regret_dossiers(self, top_k: int = 5) -> List[EnvironmentDossier]:
        """Retrieve top-k feasible high-regret failure dossiers to condition next ED iteration."""
        feasible = [d for d in self.dossiers if d.feasible]
        feasible.sort(key=lambda d: d.regret * (1.0 + 0.5 * d.tac_err_excess), reverse=True)
        return feasible[:top_k]

    def sample_historical_frontier(self, count: int, rng: Optional[np.random.Generator] = None) -> List[EnvironmentDossier]:
        admitted = [d for d in self.dossiers if d.admitted]
        if not admitted:
            return []
        gen = rng or np.random.default_rng()
        idx = gen.choice(len(admitted), size=min(count, len(admitted)), replace=False)
        return [admitted[int(i)] for i in idx]

    def diversity_entropy(self) -> float:
        """Shannon diversity entropy across tactile taxonomy tags & domain families in M."""
        if not self.dossiers:
            return 0.0
        counts: Dict[str, int] = {}
        for d in self.dossiers:
            key = d.domain_family
            counts[key] = counts.get(key, 0) + 1
            for t in d.tactile_tags:
                counts[f"tag:{t}"] = counts.get(f"tag:{t}", 0) + 1
        total = float(sum(counts.values()))
        probs = np.array([c / total for c in counts.values()], dtype=np.float64)
        return float(-np.sum(probs * np.log(np.maximum(probs, 1e-12))))
