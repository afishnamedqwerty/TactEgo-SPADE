"""Stage 3 End-to-End Pipeline: Corpus Indexing + Prioritized Async Cosmos-Transfer & Audit Pool."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import heapq
from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple
import numpy as np

from tactile_spade.config import PipelineConfig
from tactile_spade.contracts import CosmosVisuoTactileClip, VerifiedRobotEpisode
from tactile_spade.stage2.urdf_kinematics import RobotHandURDFModel
from tactile_spade.stage3.control_exporter import MultiChannelControlExporter
from tactile_spade.stage3.corpus_index import TactileCorpusIndex
from tactile_spade.stage3.cosmos_bridge import (
    CosmosPredict25CounterfactualGenerator,
    CosmosTransfer25Client,
    CounterfactualDomainSpec,
)
from tactile_spade.stage3.hallucination_audit import CosmosAuditResult, CosmosHallucinationAuditor
from tactile_spade.storage import TactileZarrParquetStore


@dataclass
class Stage3SynthesisRecord:
    clip: CosmosVisuoTactileClip
    audit: CosmosAuditResult


class Stage3CosmosPipeline:
    """Manages Corpus Index (C) and the decoupled Async Cosmos Synthesis & Audit Queue (Section 5 & 7.3)."""

    def __init__(
        self,
        cfg: PipelineConfig,
        robot: RobotHandURDFModel,
        store: Optional[TactileZarrParquetStore] = None,
        db_path: str | Path = ":memory:",
    ) -> None:
        self.cfg = cfg
        self.robot = robot
        self.store = store
        self.corpus_index = TactileCorpusIndex(db_path=db_path)
        self.exporter = MultiChannelControlExporter(cfg.stage3, robot)
        self.transfer_client = CosmosTransfer25Client(cfg.stage3)
        self.predict_gen = CosmosPredict25CounterfactualGenerator(cfg.stage3)
        self.auditor = CosmosHallucinationAuditor(cfg.stage3.audit_gate)

        # Prioritized async synthesis queue (max-heap via negative regret priority) & Pool 2 background executor
        self._lock = threading.Lock()
        self._queue: List[Tuple[float, int, VerifiedRobotEpisode, Optional[CounterfactualDomainSpec]]] = []
        self._seq_counter = 0
        self.visuomotor_buffer: List[Tuple[CosmosVisuoTactileClip, VerifiedRobotEpisode]] = []
        self.prompt_tuning_log: List[Dict[str, object]] = []
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cosmos_pool2")
        self._pending_futures: List[Future[Stage3SynthesisRecord]] = []

    def index_episodes(self, episodes: List[VerifiedRobotEpisode]) -> int:
        for ep in episodes:
            self.corpus_index.add_episode(ep)
        return len(self.corpus_index)

    def enqueue_for_synthesis(
        self,
        ep: VerifiedRobotEpisode,
        regret_priority: float = 1.0,
        domain: Optional[CounterfactualDomainSpec] = None,
    ) -> None:
        with self._lock:
            self._seq_counter += 1
            heapq.heappush(self._queue, (-float(regret_priority), self._seq_counter, ep, domain))

    def submit_async_synthesis(
        self,
        ep: VerifiedRobotEpisode,
        domain: Optional[CounterfactualDomainSpec] = None,
        height: int = 96,
        width: int = 128,
        max_frames: int = 12,
    ) -> Future[Stage3SynthesisRecord]:
        """Section 7.3 Strict Two-Timescale Decoupling: non-blocking dispatch to Pool 2 background worker."""
        fut = self._executor.submit(
            self.process_episode,
            ep,
            domain,
            height,
            width,
            max_frames,
            False,
        )
        with self._lock:
            self._pending_futures.append(fut)
        return fut

    def collect_async_results(self, block: bool = False) -> Tuple[List[Stage3SynthesisRecord], Dict[str, float]]:
        """Harvest completed Pool 2 Cosmos-Transfer + Cosmos-Reason2 jobs without stalling Pool 1."""
        completed: List[Stage3SynthesisRecord] = []
        still_pending: List[Future[Stage3SynthesisRecord]] = []
        with self._lock:
            futs = list(self._pending_futures)
            self._pending_futures = []
        for f in futs:
            if block or f.done():
                completed.append(f.result())
            else:
                still_pending.append(f)
        if still_pending:
            with self._lock:
                self._pending_futures.extend(still_pending)
        return completed, self._summarize_records(completed)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)

    @staticmethod
    def _summarize_records(records: List[Stage3SynthesisRecord]) -> Dict[str, float]:
        passed = sum(1 for r in records if r.audit.passed)
        return {
            "processed_clips": float(len(records)),
            "passed_clips": float(passed),
            "audit_pass_rate": float(passed / max(len(records), 1)) if records else 1.0,
            "mean_mask_iou": float(np.mean([r.audit.mask_iou_score for r in records])) if records else 0.0,
            "mean_optical_flow": float(np.mean([r.audit.optical_flow_consistency for r in records])) if records else 0.0,
            "mean_cosmos_reason": float(np.mean([r.audit.cosmos_reason_score for r in records])) if records else 0.0,
        }

    def process_episode(
        self,
        ep: VerifiedRobotEpisode,
        domain: Optional[CounterfactualDomainSpec] = None,
        height: int = 96,
        width: int = 128,
        max_frames: int = 24,
        inject_hallucination: bool = False,
    ) -> Stage3SynthesisRecord:
        dom = domain or self.predict_gen.sample_counterfactual_domains(k=1, seed=abs(hash(ep.episode_id)) % 10000)[0]
        control = self.exporter.render_control_streams(ep, height=height, width=width, max_frames=max_frames)
        spec = self.exporter.build_controlnet_spec(ep.episode_id, prompt=dom.prompt)
        photoreal = self.transfer_client.synthesize(
            control=control,
            controlnet_spec=spec,
            domain=dom,
            inject_hallucination=inject_hallucination,
        )
        audit = self.auditor.audit(photoreal, control)

        clip = CosmosVisuoTactileClip(
            clip_id=f"cosmos_{ep.episode_id}_{dom.domain_id}",
            source_robot_episode_id=ep.episode_id,
            fps=control.fps,
            T=photoreal.shape[0],
            photoreal_rgb=photoreal,
            sim_depth=control.depth,
            sim_seg=control.seg,
            sim_edge=control.edge,
            prompt=dom.prompt,
            negative_prompt=str(spec["negative_prompt"]),
            controlnet_spec=spec,
            mask_iou_score=audit.mask_iou_score,
            cosmos_reason_score=audit.cosmos_reason_score,
            passed_audit=audit.passed,
            domain_tags=list(dom.domain_tags),
        )

        if audit.passed:
            with self._lock:
                self.visuomotor_buffer.append((clip, ep))
                if self.store is not None:
                    self.store.save_cosmos_clip(clip)
        else:
            # Section 5.3: Rejected clips logged back to prompt-tuning feedback loop
            with self._lock:
                self.prompt_tuning_log.append(
                    {
                        "clip_id": clip.clip_id,
                        "prompt": dom.prompt,
                        "mask_iou": audit.mask_iou_score,
                        "optical_flow": audit.optical_flow_consistency,
                        "reason_score": audit.cosmos_reason_score,
                        "findings": list(audit.findings),
                    }
                )

        return Stage3SynthesisRecord(clip=clip, audit=audit)

    def drain_synthesis_queue(
        self,
        max_items: int = 16,
        height: int = 96,
        width: int = 128,
        max_frames: int = 20,
    ) -> Tuple[List[Stage3SynthesisRecord], Dict[str, float]]:
        records: List[Stage3SynthesisRecord] = []
        to_run = []
        with self._lock:
            while self._queue and len(to_run) < max_items:
                _, _, ep, dom = heapq.heappop(self._queue)
                to_run.append((ep, dom))
        for ep, dom in to_run:
            records.append(self.process_episode(ep, domain=dom, height=height, width=width, max_frames=max_frames))
        return records, self._summarize_records(records)
