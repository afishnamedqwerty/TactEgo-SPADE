"""Tactile-SPADE Third-Party Integration Config Loader & Live Environment Diagnostic Probe (`check-integrations`)."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel, Field

from tactile_spade.v2.connectors import (
    FoundationConnectorConfig,
    FoundationModelConnector,
    PerceptionCheckpointSpec,
    Stage1PerceptionConnectorRegistry,
    Stage3CosmosNIMConnector,
)


class ComputeStorageIntegrationConfig(BaseModel):
    ray_address: Optional[str] = None
    object_store_uri: str = "data/tactile_spade_store"
    vector_db_provider: str = "duckdb_local"
    vector_db_uri: Optional[str] = None


class Stage1IntegrationConfig(BaseModel):
    video_decoder: str = "auto"
    hamer_ckpt: Optional[str] = None
    grounded_sam2_ckpt: Optional[str] = None
    droid_slam_ckpt: Optional[str] = None
    dinov2_model: str = "facebook/dinov2-large"
    openclip_model: str = "ViT-L-14"
    sam3d_trellis_ckpt: Optional[str] = None
    foundationpose_ckpt: Optional[str] = None
    egophi_ckpt: Optional[str] = None
    pressureformer_ckpt: Optional[str] = None


class Stage2IntegrationConfig(BaseModel):
    pinocchio_enabled: bool = True
    dex_retargeting_enabled: bool = True
    primary_gpu_backend: str = "newton_isaac_lab"
    sim2sim_cross_check_backend: str = "mujoco_mjx"
    drake_hydroelastic_qa: bool = True


class Stage3IntegrationConfig(BaseModel):
    api_key_env: str = "NGC_API_KEY"
    transfer_2_5_endpoint: Optional[str] = None
    predict_2_5_endpoint: Optional[str] = None
    reason_2_endpoint: Optional[str] = None


class Stage4EDIntegrationConfig(BaseModel):
    provider: str = "local_structured"
    model_name: str = "gemini-2.5-pro"
    endpoint_url: Optional[str] = None
    api_key_env: str = "TACTILE_SPADE_LLM_API_KEY"
    checkpoint_path: Optional[str] = None


class Stage4PolicyIntegrationConfig(BaseModel):
    architecture: str = "action_chunked_vla_wam"
    pretrained_checkpoint: Optional[str] = None
    freeze_vision_backbone: bool = False


class Stage4IntegrationConfig(BaseModel):
    task_planner_and_ed: Stage4EDIntegrationConfig = Field(default_factory=Stage4EDIntegrationConfig)
    student_policy_backbone: Stage4PolicyIntegrationConfig = Field(default_factory=Stage4PolicyIntegrationConfig)


class HardwareSafetyIntegrationConfig(BaseModel):
    ros2_enabled: bool = False
    tactile_sensor_driver: str = "sim_sdf_elastomer"
    wrist_ft_driver: str = "sim_ft"
    cbf_hard_safety_shield: bool = True
    real2sim_auto_ingest: bool = True


class IntegrationsConfig(BaseModel):
    compute_and_storage: ComputeStorageIntegrationConfig = Field(default_factory=ComputeStorageIntegrationConfig)
    stage1_perception: Stage1IntegrationConfig = Field(default_factory=Stage1IntegrationConfig)
    stage2_kinematics_and_physics: Stage2IntegrationConfig = Field(default_factory=Stage2IntegrationConfig)
    stage3_nvidia_cosmos: Stage3IntegrationConfig = Field(default_factory=Stage3IntegrationConfig)
    stage4_foundation_and_policy: Stage4IntegrationConfig = Field(default_factory=Stage4IntegrationConfig)
    hardware_and_safety: HardwareSafetyIntegrationConfig = Field(default_factory=HardwareSafetyIntegrationConfig)

    def build_foundation_connector(self) -> FoundationModelConnector:
        ed = self.stage4_foundation_and_policy.task_planner_and_ed
        return FoundationModelConnector(
            FoundationConnectorConfig(
                provider=ed.provider,
                model_name=ed.model_name,
                endpoint_url=ed.endpoint_url,
                api_key_env=ed.api_key_env,
                checkpoint_path=ed.checkpoint_path,
            )
        )

    def build_stage1_registry(self) -> Stage1PerceptionConnectorRegistry:
        s1 = self.stage1_perception
        return Stage1PerceptionConnectorRegistry(
            PerceptionCheckpointSpec(
                hamer_ckpt=s1.hamer_ckpt,
                grounded_sam2_ckpt=s1.grounded_sam2_ckpt,
                droid_slam_ckpt=s1.droid_slam_ckpt,
                dinov2_model=s1.dinov2_model,
                openclip_model=s1.openclip_model,
                sam3d_trellis_ckpt=s1.sam3d_trellis_ckpt,
                foundationpose_ckpt=s1.foundationpose_ckpt,
                egophi_ckpt=s1.egophi_ckpt,
                pressureformer_ckpt=s1.pressureformer_ckpt,
            )
        )

    def build_cosmos_connector(self) -> Stage3CosmosNIMConnector:
        s3 = self.stage3_nvidia_cosmos
        return Stage3CosmosNIMConnector(
            transfer_url=s3.transfer_2_5_endpoint,
            predict_url=s3.predict_2_5_endpoint,
            reason_url=s3.reason_2_endpoint,
            api_key_env=s3.api_key_env,
        )


def load_integrations_config(path: str | Path | None = None) -> IntegrationsConfig:
    if path is None:
        default_p = Path(__file__).resolve().parents[3] / "configs" / "integrations.yaml"
        if default_p.exists():
            path = default_p
        else:
            return IntegrationsConfig()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return IntegrationsConfig.model_validate(raw)


@dataclass
class IntegrationProbeItem:
    category: str
    component: str
    status: str          # "LIVE" | "FALLBACK_ACTIVE" | "MISSING_OPTIONAL"
    detail: str
    install_hint: str


def _has_module(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def probe_all_integrations(cfg: Optional[IntegrationsConfig] = None) -> List[IntegrationProbeItem]:
    """Audit all core & optional third-party integrations and report exact live/fallback readiness."""
    icfg = cfg or load_integrations_config()
    items: List[IntegrationProbeItem] = []

    # 1. Core runtime & GPU
    import torch

    cuda_ok = torch.cuda.is_available()
    items.append(
        IntegrationProbeItem(
            category="Core Runtime",
            component="PyTorch + CUDA",
            status="LIVE" if cuda_ok else "FALLBACK_ACTIVE",
            detail=f"torch={torch.__version__}, device={torch.cuda.get_device_name(0) if cuda_ok else 'cpu'}",
            install_hint="Install CUDA-enabled PyTorch for GPU vectorized simulation.",
        )
    )
    for mod, label, hint in [
        ("zarr", "Zarr v3 Storage", "pip install zarr>=3.0"),
        ("pyarrow", "Apache Parquet Manifests", "pip install pyarrow"),
        ("duckdb", "DuckDB Metadata Store", "pip install duckdb"),
        ("osqp", "OSQP SQP & CBF Solver", "pip install osqp"),
    ]:
        ok = _has_module(mod)
        items.append(
            IntegrationProbeItem(
                category="Core Runtime",
                component=label,
                status="LIVE" if ok else "MISSING_OPTIONAL",
                detail="installed" if ok else "not installed",
                install_hint=hint,
            )
        )

    # 2. Distributed Compute & Vector DB
    for mod, label, hint in [
        ("ray", "Ray Data / Ray Train", "pip install 'ray[data]'"),
        ("pymilvus", "Milvus Vector DB", "pip install pymilvus"),
        ("qdrant_client", "Qdrant Vector DB", "pip install qdrant-client"),
    ]:
        ok = _has_module(mod)
        items.append(
            IntegrationProbeItem(
                category="Cluster & Vector DB",
                component=label,
                status="LIVE" if ok else "FALLBACK_ACTIVE",
                detail="installed" if ok else "using local batch / DuckDB vector fallback",
                install_hint=hint,
            )
        )

    # 3. Stage 1 Video & Perception Checkpoints
    s1_reg = icfg.build_stage1_registry()
    rep = s1_reg.availability_report()
    items.append(
        IntegrationProbeItem(
            category="Stage 1 Perception",
            component="Video Decoder (decord/PyAV/OpenCV)",
            status="LIVE" if rep["video_decoder"] != "numpy_array_fallback" else "FALLBACK_ACTIVE",
            detail=rep["video_decoder"],
            install_hint="pip install decord av opencv-python",
        )
    )
    for key in ("hamer", "grounded_sam2", "droid_slam", "sam3d_trellis", "foundationpose", "egophi", "pressureformer"):
        st = rep[key]
        is_live = st.startswith("loaded:")
        items.append(
            IntegrationProbeItem(
                category="Stage 1 Perception",
                component=key,
                status="LIVE" if is_live else "FALLBACK_ACTIVE",
                detail=st,
                install_hint=f"Set stage1_perception.{key}_ckpt in configs/integrations.yaml",
            )
        )

    # 4. Stage 2 & Multi-Engine Physics SDKs
    for mod, label, hint in [
        ("pinocchio", "Pinocchio Analytical Dynamics", "conda install -c conda-forge pinocchio  # or pip install pin"),
        ("dex_retargeting", "dex-retargeting (AnyTeleop)", "pip install dex-retargeting"),
        ("warp", "NVIDIA Warp / Newton Physics", "pip install warp-lang  # + NVIDIA Newton / Isaac Lab"),
        ("mujoco", "MuJoCo / MJX Engine", "pip install mujoco mujoco-mjx"),
        ("pydrake", "Drake Hydroelastic Contact", "pip install drake"),
        ("pxr", "OpenUSD Python SDK (pxr)", "pip install usd-core"),
    ]:
        ok = _has_module(mod)
        items.append(
            IntegrationProbeItem(
                category="Physics & Kinematics",
                component=label,
                status="LIVE" if ok else "FALLBACK_ACTIVE",
                detail="native SDK detected" if ok else "using built-in verified Python/PyTorch/USDA/MJCF/SDF implementation",
                install_hint=hint,
            )
        )

    # 5. Stage 3 NVIDIA Cosmos NIM
    cosmos = icfg.build_cosmos_connector()
    items.append(
        IntegrationProbeItem(
            category="Stage 3 NVIDIA Cosmos",
            component="Cosmos-Transfer 2.5 / Predict 2.5 / Reason 2",
            status="LIVE" if cosmos.is_live else "FALLBACK_ACTIVE",
            detail="live NIM endpoint configured" if cosmos.is_live else "local geometry-locked renderer + dual audit active",
            install_hint="Export NGC_API_KEY and set stage3_nvidia_cosmos.transfer_2_5_endpoint in configs/integrations.yaml",
        )
    )

    # 6. Stage 4 Frontier VLM / LLM / WAM & Pretrained Policy Backbone
    ed_cfg = icfg.stage4_foundation_and_policy.task_planner_and_ed
    ed_live = bool(ed_cfg.endpoint_url and os.environ.get(ed_cfg.api_key_env))
    items.append(
        IntegrationProbeItem(
            category="Stage 4 Foundation Models",
            component=f"VLM/Frontier/WAM Planner & ED ({ed_cfg.provider})",
            status="LIVE" if ed_live else "FALLBACK_ACTIVE",
            detail=f"model={ed_cfg.model_name}" if ed_live else f"local structured SASH/ED active ({ed_cfg.model_name})",
            install_hint=f"Export {ed_cfg.api_key_env} and set stage4_foundation_and_policy.task_planner_and_ed.endpoint_url",
        )
    )
    pol_ckpt = icfg.stage4_foundation_and_policy.student_policy_backbone.pretrained_checkpoint
    pol_live = bool(pol_ckpt and Path(pol_ckpt).exists())
    items.append(
        IntegrationProbeItem(
            category="Stage 4 Foundation Models",
            component="Action-Chunked VLA / DiT / WAM Policy Backbone",
            status="LIVE" if pol_live else "FALLBACK_ACTIVE",
            detail=f"checkpoint={pol_ckpt}" if pol_live else "training ActionChunkedVLAWAMPolicy from scratch",
            install_hint="Set stage4_foundation_and_policy.student_policy_backbone.pretrained_checkpoint in configs/integrations.yaml",
        )
    )

    # 7. Real-Robot Hardware Bridges
    ros_ok = _has_module("rclpy")
    items.append(
        IntegrationProbeItem(
            category="Hardware & Safety",
            component="ROS 2 Robot / Tactile / F-T Bridge",
            status="LIVE" if ros_ok else "FALLBACK_ACTIVE",
            detail="rclpy detected" if ros_ok else "offline Real-to-Sim log calibrator + CBF shield active",
            install_hint="Source ROS 2 Jazzy/Humble + install GelSight/uSkin/ATI NetFT drivers",
        )
    )
    return items


def render_integration_probe_table(items: List[IntegrationProbeItem]) -> str:
    lines = [
        "# Tactile-SPADE Third-Party Integration Diagnostics",
        "",
        "| Category | Component | Status | Detail | Setup Hint |",
        "| --- | --- | --- | --- | --- |",
    ]
    for it in items:
        lines.append(f"| {it.category} | {it.component} | `{it.status}` | {it.detail} | `{it.install_hint}` |")
    return "\n".join(lines) + "\n"
