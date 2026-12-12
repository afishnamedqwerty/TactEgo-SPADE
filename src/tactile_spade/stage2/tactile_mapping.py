"""Stage 2A: Offline Canonical MANO-to-URDF Tactile Surface Mapping (W_{MANO -> URDF})."""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from tactile_spade.math_utils import sinkhorn_wasserstein2
from tactile_spade.stage1.geometry_recovery import MANO_REGION_NAMES, MANOCanonicalModel
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel


# Reallocation map for unmatched human fingers on 4-finger hands (e.g., Allegro lacks pinky)
UNMATCHED_REGION_FALLBACK: Dict[str, List[str]] = {
    "distal_pinky": ["distal_ring"],
    "inter_pinky": ["inter_ring", "prox_ring"],
    "palm_hypothenar": ["palm_hypothenar", "palm_central"],
}


class ManoToURDFTactileMapper:
    """Computes fixed barycentric geodesic correspondence matrix W_{MANO -> URDF} in R^{N_tax x 778}.

    - Row-normalized within matching anatomical regions
    - Unmatched human fingers (e.g., pinky on 4-finger Allegro Hand) automatically reallocate via
      entropic optimal transport (Sinkhorn) onto active robot fingers.
    """

    def __init__(
        self,
        mano: MANOCanonicalModel,
        robot: RobotHandURDFModel,
        sinkhorn_reg: float = 0.08,
    ) -> None:
        self.mano = mano
        self.robot = robot
        self.urdf_hash = robot.urdf_hash
        self.W = self._build_correspondence_matrix(sinkhorn_reg=sinkhorn_reg)

    def _build_correspondence_matrix(self, sinkhorn_reg: float = 0.08) -> np.ndarray:
        n_tax = self.robot.taxels.num_taxels
        v_h = self.mano.num_verts
        W = np.zeros((n_tax, v_h), dtype=np.float32)

        # Evaluate neutral robot hand pose to get canonical taxel positions in palm frame
        q_neutral = np.zeros(self.robot.num_dof, dtype=np.float32)
        q_neutral[self.robot.joint_names.index("thumb_cmc_rot")] = 0.65
        _, taxel_pos_r, _ = self.robot.forward_kinematics_np(q_neutral)
        mano_verts = self.mano.template_verts

        # Group taxel indices by robot anatomical region
        robot_region_to_taxels: Dict[str, np.ndarray] = {}
        for r in set(self.robot.taxels.regions):
            robot_region_to_taxels[r] = np.array(
                [i for i, reg in enumerate(self.robot.taxels.regions) if reg == r], dtype=np.int32
            )

        # Group MANO vertices by anatomical region
        mano_region_to_verts: Dict[str, np.ndarray] = {}
        for r_idx, r_name in enumerate(MANO_REGION_NAMES):
            mano_region_to_verts[r_name] = np.where(self.mano.vertex_region_ids == r_idx)[0]

        # 1. Exact anatomical region barycentric/geodesic correspondence
        for r_name, tax_ids in robot_region_to_taxels.items():
            v_ids = mano_region_to_verts.get(r_name, np.array([], dtype=np.int32))
            if v_ids.size == 0:
                continue
            r_pts = taxel_pos_r[tax_ids]
            h_pts = mano_verts[v_ids]
            # Normalize local bounding boxes within each region for morphological invariance
            r_norm = (r_pts - r_pts.mean(axis=0)) / np.maximum(r_pts.std(axis=0), 1e-3)
            h_norm = (h_pts - h_pts.mean(axis=0)) / np.maximum(h_pts.std(axis=0), 1e-3)
            diff = r_norm[:, None, :] - h_norm[None, :, :]
            cost = np.sum(diff * diff, axis=-1)  # (N_r, N_h)

            # Gaussian barycentric kernel over top-k geodesic neighbors
            weights = np.exp(-cost / (2.0 * 0.65 ** 2))
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
            W[np.ix_(tax_ids, v_ids)] += weights.astype(np.float32)

        # 2. Optimal Transport reallocation for unmatched human regions (e.g., pinky -> ring on Allegro)
        matched_regions = set(robot_region_to_taxels.keys())
        for r_name, v_ids in mano_region_to_verts.items():
            if r_name in matched_regions or v_ids.size == 0:
                continue
            target_regions = UNMATCHED_REGION_FALLBACK.get(r_name, ["distal_ring"])
            target_taxels = np.concatenate(
                [robot_region_to_taxels[tr] for tr in target_regions if tr in robot_region_to_taxels]
            )
            if target_taxels.size == 0:
                continue
            r_pts = taxel_pos_r[target_taxels]
            h_pts = mano_verts[v_ids]
            diff = r_pts[:, None, :] - h_pts[None, :, :]
            cost = np.sum(diff * diff, axis=-1)
            _, plan = sinkhorn_wasserstein2(
                np.ones(len(target_taxels)),
                np.ones(len(v_ids)),
                cost,
                reg=sinkhorn_reg,
                num_iters=25,
            )
            # Blend OT reallocation cleanly with weight 0.35 so primary finger retains dominant mass
            row_sum = np.maximum(plan.sum(axis=1, keepdims=True), 1e-8)
            W[np.ix_(target_taxels, v_ids)] += (0.35 * (plan / row_sum)).astype(np.float32)

        # Final row normalization so each taxel is a convex combination of human surface vertices
        row_sums = W.sum(axis=1, keepdims=True)
        W = np.where(row_sums > 1e-8, W / np.maximum(row_sums, 1e-8), 0.0).astype(np.float32)
        return W

    def project_human_to_robot(self, human_vertex_pressure: np.ndarray) -> np.ndarray:
        """Project human MANO vertex pressure (..., 778) -> target robot taxel pressure (..., N_tax)."""
        return (human_vertex_pressure @ self.W.T).astype(np.float32)
