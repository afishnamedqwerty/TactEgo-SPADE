"""Stage 2 End-to-End Pipeline: MANO->URDF Mapping + Hypothesis-Grid SQP + GPU Physics Verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from tactile_spade.config import PipelineConfig
from tactile_spade.contracts import HumanTactileEpisode, VerifiedRobotEpisode
from tactile_spade.math_utils import AnalyticObjectSDF
from tactile_spade.stage1.geometry_recovery import MANOCanonicalModel
from tactile_spade.stage2.inverse_dynamics import generate_physics_hypothesis_grid
from tactile_spade.stage2.physics_verifier import Stage2GateResult, VectorizedPhysicsReplayVerifier
from tactile_spade.stage2.sqp_retargeting import CoupledKinetoStaticRetargeter, SQPRetargetingResult
from tactile_spade.stage2.tactile_mapping import ManoToURDFTactileMapper
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel
from tactile_spade.storage import TactileZarrParquetStore


@dataclass
class Stage2Artifact:
    episode: VerifiedRobotEpisode
    sqp_result: SQPRetargetingResult
    gate: Stage2GateResult


class Stage2RetargetingPipeline:
    """Orchestrates Step 2A (MANO->URDF mapping), Step 2B (Coupled SQP over mass/friction hypotheses),
    and Step 2C (GPU Compliant SDF Physics Replay & Hard Admission Gate)."""

    def __init__(
        self,
        cfg: PipelineConfig,
        store: Optional[TactileZarrParquetStore] = None,
        base_dir: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        urdf_path = cfg.resolve_path(cfg.robot.urdf_path, base_dir=base_dir)
        self.robot = RobotHandURDFModel(urdf_path)
        self.mano = MANOCanonicalModel(cfg.stage1.mano_num_verts)
        self.mapper = ManoToURDFTactileMapper(self.mano, self.robot)
        self.retargeter = CoupledKinetoStaticRetargeter(
            robot=self.robot,
            mapper=self.mapper,
            cfg=cfg.stage2.sqp,
            max_contacts=cfg.robot.max_contacts,
            gravity=cfg.simulator.gravity,
        )
        self.verifier = VectorizedPhysicsReplayVerifier(cfg, self.robot)

    def retarget_episode(
        self,
        human_ep: HumanTactileEpisode,
        object_sdf: AnalyticObjectSDF,
        max_hypotheses: int = 3,
    ) -> Stage2Artifact:
        hyps = generate_physics_hypothesis_grid(
            shape=object_sdf.shape,
            extents=tuple(float(x) for x in object_sdf.extents),  # type: ignore[arg-type]
            masses=self.cfg.stage2.sqp.mass_hypotheses_kg,
            mus=self.cfg.stage2.sqp.mu_hypotheses,
        )
        # Sweep a representative subset of hypotheses (mass-friction bracket) and keep best verified replay
        step = max(1, len(hyps) // max(1, max_hypotheses))
        candidates = hyps[::step][:max_hypotheses]

        best_artifact: Optional[Stage2Artifact] = None
        best_score = float("inf")

        for hyp in candidates:
            sqp_res = self.retargeter.retarget(human_ep, object_sdf, hyp)
            robot_ep, gate = self.verifier.verify_replay(human_ep, sqp_res, object_sdf)
            score = gate.max_pos_err_m * 100.0 + gate.max_rot_err_deg * 0.5 + (0.0 if gate.passed else 1000.0)
            if score < best_score:
                best_score = score
                best_artifact = Stage2Artifact(episode=robot_ep, sqp_result=sqp_res, gate=gate)
            if gate.passed:
                break

        assert best_artifact is not None
        if best_artifact.gate.passed and self.store is not None:
            self.store.save_robot_episode(best_artifact.episode)
        return best_artifact

    def process_batch(
        self,
        items: List[Tuple[HumanTactileEpisode, AnalyticObjectSDF]],
        max_hypotheses: int = 3,
    ) -> Tuple[List[Stage2Artifact], Dict[str, float]]:
        artifacts = [self.retarget_episode(ep, sdf, max_hypotheses=max_hypotheses) for ep, sdf in items]
        passed = sum(1 for a in artifacts if a.gate.passed)
        summary = {
            "total_episodes": float(len(artifacts)),
            "passed_episodes": float(passed),
            "admission_rate": float(passed / max(len(artifacts), 1)),
            "mean_sqp_ms": float(np.mean([a.sqp_result.mean_solve_ms for a in artifacts])) if artifacts else 0.0,
            "mean_pos_err_m": float(np.mean([a.gate.max_pos_err_m for a in artifacts])) if artifacts else 0.0,
            "mean_rot_err_deg": float(np.mean([a.gate.max_rot_err_deg for a in artifacts])) if artifacts else 0.0,
        }
        return artifacts, summary
