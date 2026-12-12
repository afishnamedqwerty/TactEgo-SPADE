"""Stage 3.1: Multimodal Tactile Corpus Index (C) — DuckDB Structured Metadata + Vector Search."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import duckdb
import numpy as np

from tactile_spade.contracts import VerifiedRobotEpisode


# Canonical Feix 33-Grasp Taxonomy (Section 5.1)
FEIX_33_GRASP_TAXONOMY: List[str] = [
    "large_diameter", "small_diameter", "medium_wrap", "adducted_thumb", "light_tool",
    "prismatic_4_finger", "prismatic_3_finger", "prismatic_2_finger", "palmar_pinch",
    "power_disk", "power_sphere", "precision_disk", "precision_sphere", "tripod",
    "fixed_hook", "lateral", "index_finger_extension", "extension_type", "distal_type",
    "writing_tripod", "tripod_variation", "parallel_extension", "adduction_grip",
    "tip_pinch", "lateral_tripod", "sphere_4_finger", "quadpod", "sphere_3_finger",
    "stick", "palmar", "ring", "ventral", "inferior_pincer",
]


@dataclass
class CorpusEntry:
    episode_id: str
    source_human_id: str
    feix_grasp_class: str
    peak_pressure_kpa: float
    peak_shear_normal_ratio: float
    mass_kg: float
    mu_static: float
    articulation_dofs: int
    occlusion_fraction: float
    semantic_tags: List[str]
    embedding: np.ndarray


def classify_feix_grasp(ep: VerifiedRobotEpisode) -> Tuple[str, np.ndarray]:
    """Classify VerifiedRobotEpisode into the Feix 33-grasp taxonomy and produce a 33-D soft vector."""
    probs = np.full(len(FEIX_33_GRASP_TAXONOMY), 0.01, dtype=np.float32)
    # Inspect pressure across pads: fingertips (0,3,6,9) vs palm (13,14,15)
    pad_means = ep.canonical_pressure_img.mean(axis=(0, 2, 3))  # (16,)
    tip_p = float(pad_means[[0, 3, 6, 9]].sum())
    palm_p = float(pad_means[[13, 14, 15]].sum())
    peak_kpa = float(np.max(ep.taxel_pressure_pa)) / 1000.0

    if palm_p > tip_p * 0.4:
        cls_name = "medium_wrap"
    elif peak_kpa < 15.0:
        cls_name = "tip_pinch"
    elif ep.object_dof_q is not None:
        cls_name = "precision_disk"
    elif pad_means[6] > pad_means[0] * 0.3:
        cls_name = "prismatic_4_finger"
    else:
        cls_name = "tripod"

    idx = FEIX_33_GRASP_TAXONOMY.index(cls_name)
    probs[idx] = 0.85
    probs /= float(np.sum(probs))
    return cls_name, probs


def compute_multimodal_embedding(ep: VerifiedRobotEpisode) -> Tuple[np.ndarray, str, float, float]:
    """Build concatenated visual-tactile clip descriptor:
      [visual/kinematic summary (16) || force-wrench spectrogram (24) || Feix 33-grasp vector (33)] -> 73-D unit vector.
    """
    # 1. Kinematic & pressure spatial descriptor (16-D pad pressure distribution)
    pad_feat = ep.canonical_pressure_img.mean(axis=(0, 2, 3)).astype(np.float32)  # (16,)
    pad_feat = pad_feat / max(float(np.linalg.norm(pad_feat)), 1e-6)

    # 2. Force-wrench spectrogram embedding (6 channels x 4 frequency bins = 24-D)
    wrench = ep.object_net_wrench_world.astype(np.float32)  # (T, 6)
    spec = np.abs(np.fft.rfft(wrench, axis=0))  # (F, 6)
    n_bins = 4
    spec_bins = np.zeros((n_bins, 6), dtype=np.float32)
    for b in range(n_bins):
        lo = (b * spec.shape[0]) // n_bins
        hi = max(lo + 1, ((b + 1) * spec.shape[0]) // n_bins)
        spec_bins[b] = spec[lo:hi].mean(axis=0)
    spec_vec = spec_bins.ravel()
    spec_vec = spec_vec / max(float(np.linalg.norm(spec_vec)), 1e-6)

    # 3. Feix 33-grasp taxonomy vector (33-D)
    grasp_cls, grasp_vec = classify_feix_grasp(ep)

    emb = np.concatenate([pad_feat, spec_vec, grasp_vec], axis=0).astype(np.float32)
    emb = emb / max(float(np.linalg.norm(emb)), 1e-6)

    # Peak pressure (kPa) and peak shear-to-normal ratio ||f_t|| / f_n
    peak_kpa = float(np.max(ep.taxel_pressure_pa)) / 1000.0
    fn = np.sum(ep.contact_forces_world * ep.contact_normals_world, axis=-1)
    f_tan = ep.contact_forces_world - fn[..., None] * ep.contact_normals_world
    tan_mag = np.linalg.norm(f_tan, axis=-1)
    active = fn > 0.05
    peak_shear_ratio = float(np.max(tan_mag[active] / np.maximum(fn[active], 1e-4))) if np.any(active) else 0.0
    return emb, grasp_cls, peak_kpa, peak_shear_ratio


class TactileCorpusIndex:
    """Hybrid Vector + DuckDB Structured Metadata Database for Verified Tactile Corpus (C)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = duckdb.connect(self.db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS corpus_episodes (
                episode_id VARCHAR PRIMARY KEY,
                source_human_id VARCHAR,
                feix_grasp_class VARCHAR,
                peak_pressure_kpa DOUBLE,
                peak_shear_normal_ratio DOUBLE,
                mass_kg DOUBLE,
                mu_static DOUBLE,
                articulation_dofs INTEGER,
                occlusion_fraction DOUBLE,
                semantic_tags VARCHAR
            )
            """
        )
        self._embeddings: Dict[str, np.ndarray] = {}
        self._entries: Dict[str, CorpusEntry] = {}

    def add_episode(
        self,
        ep: VerifiedRobotEpisode,
        occlusion_fraction: float = 0.18,
        extra_tags: Optional[List[str]] = None,
    ) -> CorpusEntry:
        emb, grasp_cls, peak_kpa, peak_shear = compute_multimodal_embedding(ep)
        # Cosmos-Reason2 semantic skill tag augmentation covering all 5 canonical tags
        inferred_tags = list(ep.tactile_taxonomy_tags)
        if occlusion_fraction >= 0.45:
            inferred_tags.append("blind-regrasp")
        if ep.T > 2:
            # Check rotational object displacement for in-hand gaiting
            dR = ep.object_T_world[-1, :3, :3] @ ep.object_T_world[0, :3, :3].T
            ang = float(np.arccos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0)))
            if ang > 0.25:
                inferred_tags.append("in-hand-gait")
        tags = sorted(set(inferred_tags + (extra_tags or [])))
        art_dofs = int(ep.object_dof_q.shape[1]) if ep.object_dof_q is not None else 0
        mass = float(ep.verified_physics.get("mass", 0.2))
        mu = float(ep.verified_physics.get("mu_static", 0.55))

        self.conn.execute("DELETE FROM corpus_episodes WHERE episode_id = ?", [ep.episode_id])
        self.conn.execute(
            """
            INSERT INTO corpus_episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ep.episode_id,
                ep.source_human_id,
                grasp_cls,
                peak_kpa,
                peak_shear,
                mass,
                mu,
                art_dofs,
                float(occlusion_fraction),
                ",".join(tags),
            ],
        )
        entry = CorpusEntry(
            episode_id=ep.episode_id,
            source_human_id=ep.source_human_id,
            feix_grasp_class=grasp_cls,
            peak_pressure_kpa=peak_kpa,
            peak_shear_normal_ratio=peak_shear,
            mass_kg=mass,
            mu_static=mu,
            articulation_dofs=art_dofs,
            occlusion_fraction=float(occlusion_fraction),
            semantic_tags=tags,
            embedding=emb,
        )
        self._embeddings[ep.episode_id] = emb
        self._entries[ep.episode_id] = entry
        return entry

    def __len__(self) -> int:
        return len(self._entries)

    def query_by_physics(
        self,
        min_mu: float = 0.0,
        max_mu: float = 10.0,
        max_pressure_kpa: float = 1e6,
        tag_contains: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        sql = """
            SELECT episode_id, feix_grasp_class, peak_pressure_kpa, peak_shear_normal_ratio,
                   mass_kg, mu_static, articulation_dofs, semantic_tags
            FROM corpus_episodes
            WHERE mu_static >= ? AND mu_static <= ? AND peak_pressure_kpa <= ?
        """
        params: List[Any] = [min_mu, max_mu, max_pressure_kpa]
        if tag_contains:
            sql += " AND semantic_tags LIKE ?"
            params.append(f"%{tag_contains}%")
        sql += " ORDER BY peak_shear_normal_ratio DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(sql, params).fetchall()
        cols = [
            "episode_id", "feix_grasp_class", "peak_pressure_kpa", "peak_shear_normal_ratio",
            "mass_kg", "mu_static", "articulation_dofs", "semantic_tags",
        ]
        return [dict(zip(cols, r)) for r in rows]

    def query_similar(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[CorpusEntry, float]]:
        if not self._embeddings:
            return []
        q = query_embedding.astype(np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-6)
        scored = []
        for ep_id, emb in self._embeddings.items():
            sim = float(np.dot(q, emb))
            scored.append((self._entries[ep_id], sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def sample_seed(self, rng: Optional[np.random.Generator] = None) -> Optional[CorpusEntry]:
        if not self._entries:
            return None
        ids = list(self._entries.keys())
        gen = rng or np.random.default_rng()
        return self._entries[ids[int(gen.integers(0, len(ids)))]]
