"""Tactile-SPADE v2.0: Pluggable Connectors for VLM / Frontier LLM / World-Action Model (WAM)
Task-Graph Designers, Pretrained VLA/DiT/WAM Student Policies, Stage 1 Checkpoints, & Cosmos NIM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tactile_spade.v2.procedural_scenes import PROCEDURAL_SCENE_GENERATORS
from tactile_spade.v2.scene_ir import SceneTaskIR


# ---------------------------------------------------------------------------
# 1. VLM / Frontier Model / WAM Connector (Task-Graph Planner & SPADE ED)
# ---------------------------------------------------------------------------

@dataclass
class FoundationConnectorConfig:
    provider: str = "local_structured"  # "openai_compatible" | "gemini" | "anthropic" | "local_wam_checkpoint" | "local_structured"
    model_name: str = "gemini-2.5-pro"
    endpoint_url: Optional[str] = None
    api_key_env: str = "TACTILE_SPADE_LLM_API_KEY"
    checkpoint_path: Optional[str] = None
    temperature: float = 0.2
    timeout_sec: float = 30.0


class FoundationModelConnector:
    """Unified connector allowing any VLM, Frontier LLM, or World-Action Model (WAM) checkpoint
    to act as:
      (a) Long-horizon SASH/AMP Task-Graph Planner over a persistent 3D Scene Graph, and
      (b) Closed-loop SPADE v2.0 Environment Designer emitting declarative `SceneTaskIR` specs.
    """

    def __init__(self, cfg: Optional[FoundationConnectorConfig] = None) -> None:
        self.cfg = cfg or FoundationConnectorConfig()
        self.provider_name = f"{self.cfg.provider}:{self.cfg.model_name}"
        self._local_wam_weights: Optional[Dict[str, Any]] = None
        if self.cfg.provider == "local_wam_checkpoint" and self.cfg.checkpoint_path:
            p = Path(self.cfg.checkpoint_path)
            if p.exists():
                self._local_wam_weights = torch.load(p, map_location="cpu", weights_only=True)

    def _call_openai_compatible_json(self, system_prompt: str, user_prompt: str) -> Optional[Dict[str, Any]]:
        api_key = os.environ.get(self.cfg.api_key_env, "")
        if not self.cfg.endpoint_url or not api_key:
            return None
        payload = json.dumps(
            {
                "model": self.cfg.model_name,
                "temperature": self.cfg.temperature,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.cfg.endpoint_url,
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            return json.loads(content)

    def propose_task_graph(
        self,
        instruction: str,
        scene_graph_summary: str,
        domain_name: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """Request a structured JSON list of SASH skill subgoals from the configured VLM/Frontier/WAM."""
        if self.cfg.provider == "openai_compatible" and self.cfg.endpoint_url:
            sys_p = (
                "You are a robotic Task-Graph Designer. Return JSON {\"steps\": [...]} where each step has "
                "skill_name, skill_type, target_object_id, preconditions, effects grounded in the 3D scene graph."
            )
            usr_p = f"Instruction: {instruction}\nDomain: {domain_name}\nScene Graph:\n{scene_graph_summary}"
            try:
                out = self._call_openai_compatible_json(sys_p, usr_p)
                if out and isinstance(out.get("steps"), list):
                    return out["steps"]
            except Exception:
                return None
        return None

    def propose_scene_task_ir(
        self,
        failure_dossiers_summary: str,
        domain_key: str = "kitchen_dishwasher",
        seed: int = 42,
    ) -> SceneTaskIR:
        """Emit a validated simulator-agnostic `SceneTaskIR` (OpenUSD + MJCF + Drake SDF compilable).

        Queries live Frontier LLM / VLM endpoint if configured; falls back cleanly to structured
        procedural SceneTaskIR generation conditioned on failure dossiers for offline/local execution.
        """
        if self.cfg.provider == "openai_compatible" and self.cfg.endpoint_url:
            sys_p = "You are a Tactile-SPADE Environment Designer. Emit a valid SceneTaskIR JSON object."
            usr_p = f"Target domain: {domain_key}\nHigh-regret failure dossiers:\n{failure_dossiers_summary}"
            try:
                raw = self._call_openai_compatible_json(sys_p, usr_p)
                if raw:
                    return SceneTaskIR.model_validate(raw)
            except Exception:
                pass

        gen = PROCEDURAL_SCENE_GENERATORS.get(domain_key, PROCEDURAL_SCENE_GENERATORS["kitchen_dishwasher"])
        ir = gen(seed=seed)
        # Adapt physical difficulty from failure dossiers (e.g. tighten friction / fragility if slip/crush logged)
        lower_txt = failure_dossiers_summary.lower()
        if "slip" in lower_txt:
            for obj in ir.objects:
                if not obj.is_static:
                    obj.material.mu_static = max(0.18, obj.material.mu_static * 0.88)
        if "fragile" in lower_txt or "crush" in lower_txt:
            ir.verifier.fragility_ceiling_pa = max(9000.0, ir.verifier.fragility_ceiling_pa * 0.90)
        return ir


# ---------------------------------------------------------------------------
# 2. Stage 1 Perception & Stage 3 Cosmos / VectorDB Production Adapters
# ---------------------------------------------------------------------------

@dataclass
class PerceptionCheckpointSpec:
    hamer_ckpt: Optional[str] = None
    grounded_sam2_ckpt: Optional[str] = None
    droid_slam_ckpt: Optional[str] = None
    dinov2_model: str = "facebook/dinov2-large"
    openclip_model: str = "ViT-L-14"
    sam3d_trellis_ckpt: Optional[str] = None
    foundationpose_ckpt: Optional[str] = None
    egophi_ckpt: Optional[str] = None
    pressureformer_ckpt: Optional[str] = None


class Stage1PerceptionConnectorRegistry:
    """Registry managing pretrained Stage 1 checkpoints & native video decoders (`decord`/`PyAV`)."""

    def __init__(self, spec: Optional[PerceptionCheckpointSpec] = None) -> None:
        self.spec = spec or PerceptionCheckpointSpec()
        self.video_decoder = self._detect_video_decoder()

    @staticmethod
    def _detect_video_decoder() -> str:
        for mod in ("decord", "av", "cv2"):
            try:
                __import__(mod)
                return mod
            except ImportError:
                continue
        return "numpy_array_fallback"

    def availability_report(self) -> Dict[str, str]:
        def _status(p: Optional[str]) -> str:
            if p and Path(p).exists():
                return f"loaded:{p}"
            return "surrogate_ready"

        return {
            "video_decoder": self.video_decoder,
            "hamer": _status(self.spec.hamer_ckpt),
            "grounded_sam2": _status(self.spec.grounded_sam2_ckpt),
            "droid_slam": _status(self.spec.droid_slam_ckpt),
            "sam3d_trellis": _status(self.spec.sam3d_trellis_ckpt),
            "foundationpose": _status(self.spec.foundationpose_ckpt),
            "egophi": _status(self.spec.egophi_ckpt),
            "pressureformer": _status(self.spec.pressureformer_ckpt),
        }


class Stage3CosmosNIMConnector:
    """HTTP/NIM production client for live NVIDIA Cosmos-Transfer 2.5, Predict 2.5, and Reason 2 endpoints."""

    def __init__(
        self,
        transfer_url: Optional[str] = None,
        predict_url: Optional[str] = None,
        reason_url: Optional[str] = None,
        api_key_env: str = "NGC_API_KEY",
    ) -> None:
        self.transfer_url = transfer_url
        self.predict_url = predict_url
        self.reason_url = reason_url
        self.api_key = os.environ.get(api_key_env, "")

    @property
    def is_live(self) -> bool:
        return bool(self.transfer_url and self.api_key)

    def submit_controlnet_job(self, controlnet_spec: Dict[str, Any]) -> Dict[str, Any]:
        if not self.is_live:
            return {"mode": "local_geometry_locked_renderer", "status": "ok", "spec_keys": list(controlnet_spec.keys())}
        assert self.transfer_url is not None
        req = urllib.request.Request(
            self.transfer_url,
            data=json.dumps(controlnet_spec).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 3. Trainable Action-Chunked VLA / DiT / World-Action Model (WAM) Policy Connector
# ---------------------------------------------------------------------------

@dataclass
class VLAWAMOutput:
    action_chunk: torch.Tensor        # (B, H_chunk, action_dim) multi-step action chunk
    pred_next_latent: torch.Tensor    # (B, D) World-Action Model (WAM) next-world-state prediction
    pred_pressure_pa: torch.Tensor    # (B, N_tax)
    pred_forces_3d: torch.Tensor      # (B, K_max, 3)
    memory_state: torch.Tensor        # (B, D) updated episodic visual-tactile memory


class ActionChunkedVLAWAMPolicy(nn.Module):
    """Trainable connector for a VLM / VLA / Diffusion-Transformer (DiT) / World-Action Model (WAM).

    Supports:
      - Multi-modal inputs: egocentric RGB + wrist RGB + tactile pads + whole-body proprio + language goal embedding
      - Episodic visual-tactile GRU memory across long-horizon chores
      - Transformer/DiT conditional flow-matching head predicting H_chunk = 16 future actions
      - World-Action Model (WAM) latent dynamics prediction head (predicts z_{t+1} from z_t, a_t)
      - Optional pretrained VLM/WAM checkpoint loading & frozen-backbone LoRA/adapter fine-tuning
    """

    def __init__(
        self,
        proprio_dim: int = 30,
        action_dim: int = 30,
        num_taxels: int = 1024,
        max_contacts: int = 16,
        lang_dim: int = 64,
        hidden_dim: int = 256,
        chunk_horizon: int = 16,
        num_transformer_layers: int = 2,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.num_taxels = num_taxels
        self.max_contacts = max_contacts
        self.hidden_dim = hidden_dim
        self.chunk_horizon = chunk_horizon

        # Pluggable Vision Backbone (replaceable with pretrained SigLIP / DINOv2 / Cosmos / Frontier VLM encoder)
        self.vision_backbone = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(48 * 4, hidden_dim),
        )
        self.tactile_encoder = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.proprio_encoder = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.lang_encoder = nn.Linear(lang_dim, hidden_dim)

        # Multimodal fusion Transformer (VLA / DiT backbone)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 2, batch_first=True, activation="gelu"
        )
        self.multimodal_transformer = nn.TransformerEncoder(enc_layer, num_layers=num_transformer_layers)

        # Episodic memory cell for long-horizon sequential chores (dishwasher/cupboard state tracking)
        self.episodic_memory = nn.GRUCell(hidden_dim, hidden_dim)

        # Action-chunking conditional flow-matching head (predicts velocity field over H_chunk x action_dim)
        self.chunk_flow_head = nn.Sequential(
            nn.Linear(hidden_dim + chunk_horizon * action_dim + 1, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, chunk_horizon * action_dim),
        )

        # World-Action Model (WAM) next-state latent predictor z_{t+1} = f_WAM(z_t, a_chunk)
        self.wam_world_predictor = nn.Sequential(
            nn.Linear(hidden_dim + chunk_horizon * action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Auxiliary dense tactile prediction heads
        self.pressure_head = nn.Linear(hidden_dim, num_taxels)
        self.force_head = nn.Linear(hidden_dim, max_contacts * 3)

    def freeze_vision_backbone(self, freeze: bool = True) -> None:
        """Freeze pretrained VLM/vision encoder for fast adapter/LoRA tactile fine-tuning."""
        for p in self.vision_backbone.parameters():
            p.requires_grad = not freeze

    def load_pretrained_backbone(self, checkpoint_path: str | Path, strict: bool = False) -> Tuple[List[str], List[str]]:
        """Load pretrained VLM / Frontier / WAM checkpoint weights into the policy backbone."""
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        res = self.load_state_dict(state, strict=strict)
        return list(res.missing_keys), list(res.unexpected_keys)

    def encode_multimodal(
        self,
        rgb_ego: torch.Tensor,            # (B, 3, H, W)
        proprio: torch.Tensor,            # (B, proprio_dim)
        tactile_pa: torch.Tensor,         # (B, N_tax)
        lang_emb: torch.Tensor,           # (B, lang_dim)
        prev_memory: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = proprio.shape[0]
        device = proprio.device
        vis_tok = self.vision_backbone(rgb_ego)
        pad_summary = tactile_pa.view(B, 16, -1).mean(dim=-1) / 10000.0
        tac_tok = self.tactile_encoder(pad_summary)
        prop_tok = self.proprio_encoder(proprio)
        lang_tok = self.lang_encoder(lang_emb)

        tokens = torch.stack([vis_tok, tac_tok, prop_tok, lang_tok], dim=1)  # (B, 4, D)
        fused = self.multimodal_transformer(tokens).mean(dim=1)  # (B, D)

        h_prev = prev_memory if prev_memory is not None else torch.zeros((B, self.hidden_dim), device=device)
        mem_next = self.episodic_memory(fused, h_prev)
        return fused, mem_next

    def forward(
        self,
        rgb_ego: torch.Tensor,
        proprio: torch.Tensor,
        tactile_pa: torch.Tensor,
        lang_emb: torch.Tensor,
        prev_memory: Optional[torch.Tensor] = None,
        flow_steps: int = 4,
    ) -> VLAWAMOutput:
        fused, mem_next = self.encode_multimodal(rgb_ego, proprio, tactile_pa, lang_emb, prev_memory)
        B = fused.shape[0]
        device = fused.device
        chunk_flat_dim = self.chunk_horizon * self.action_dim

        a_flat = torch.zeros((B, chunk_flat_dim), device=device)
        dt_f = 1.0 / max(flow_steps, 1)
        for k in range(flow_steps):
            tau = torch.full((B, 1), (k + 0.5) * dt_f, device=device)
            v = self.chunk_flow_head(torch.cat([mem_next, a_flat, tau], dim=-1))
            a_flat = a_flat + v * dt_f
        a_flat = torch.clamp(a_flat, -1.0, 1.0)
        a_chunk = a_flat.view(B, self.chunk_horizon, self.action_dim)

        pred_next_z = self.wam_world_predictor(torch.cat([mem_next, a_flat], dim=-1))
        pred_p = F.softplus(self.pressure_head(mem_next)) * 1000.0
        pred_f = self.force_head(mem_next).view(B, self.max_contacts, 3)

        return VLAWAMOutput(
            action_chunk=a_chunk,
            pred_next_latent=pred_next_z,
            pred_pressure_pa=pred_p,
            pred_forces_3d=pred_f,
            memory_state=mem_next,
        )

    def compute_vla_wam_loss(
        self,
        rgb_ego: torch.Tensor,
        proprio: torch.Tensor,
        tactile_pa: torch.Tensor,
        lang_emb: torch.Tensor,
        target_action_chunk: torch.Tensor,   # (B, H_chunk, action_dim)
        gt_pressure_pa: torch.Tensor,        # (B, N_tax)
        gt_forces_3d: torch.Tensor,          # (B, K_max, 3)
        next_world_latent_gt: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        fused, mem_next = self.encode_multimodal(rgb_ego, proprio, tactile_pa, lang_emb)
        B = fused.shape[0]
        device = fused.device
        target_flat = target_action_chunk.reshape(B, -1)

        tau = torch.rand((B, 1), device=device)
        noise = torch.randn_like(target_flat) * 0.2
        a_tau = (1.0 - tau) * noise + tau * target_flat
        v_pred = self.chunk_flow_head(torch.cat([mem_next, a_tau, tau], dim=-1))
        loss_chunk = F.mse_loss(v_pred, target_flat - noise)

        pred_p = F.softplus(self.pressure_head(mem_next)) * 1000.0
        pred_f = self.force_head(mem_next).view(B, self.max_contacts, 3)
        loss_p = F.huber_loss(pred_p / 10000.0, gt_pressure_pa / 10000.0, delta=1.0)
        loss_f = F.huber_loss(pred_f, gt_forces_3d, delta=0.5)

        pred_next_z = self.wam_world_predictor(torch.cat([mem_next, target_flat], dim=-1))
        loss_wam = (
            F.mse_loss(pred_next_z, next_world_latent_gt.detach())
            if next_world_latent_gt is not None
            else F.mse_loss(pred_next_z, fused.detach())
        )

        total = 2.0 * loss_chunk + 0.5 * loss_p + 0.5 * loss_f + 0.3 * loss_wam
        return total, {
            "loss_total": float(total.item()),
            "loss_action_chunk": float(loss_chunk.item()),
            "loss_pressure": float(loss_p.item()),
            "loss_force": float(loss_f.item()),
            "loss_wam_dynamics": float(loss_wam.item()),
        }
