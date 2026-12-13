# Tactile-SPADE Third-Party Integration Guide (v1.0 & v2.0)

This guide walks you step-by-step through connecting **every third-party perception model, physics engine, foundation model, vector store, NVIDIA Cosmos service, and physical robot hardware driver** to **Tactile-SPADE**.

Out of the box, Tactile-SPADE runs completely self-contained with mathematically verified local surrogates and native OpenUSD/MJCF/Drake SDF compilers. Every external integration is **opt-in and declarative** via [`configs/integrations.yaml`](configs/integrations.yaml), and can be audited at any time with:

```bash
.venv/bin/python -m tactile_spade.cli check-integrations
```

---

## Quick Integration Matrix

| Layer | Third-Party Tool / SDK | Adapter / Hook in Codebase | Mode When Unconfigured |
| --- | --- | --- | --- |
| **Compute & Storage** | Ray Data/Train, Slurm, S3/Lustre, Zarr v3, Parquet | `storage.py`, `stage1/pipeline.py` | Local chunked Zarr v3 + Parquet |
| **Stage 1 Video & Perception** | `decord`/`PyAV`, DROID-SLAM/Aria MPS, HaMeR, Grounded-SAM2, DINOv2+OpenCLIP, SAM3D/Trellis, FoundationPose, EgoPHI, PressureFormer | `v2/connectors.py` (`Stage1PerceptionConnectorRegistry`), `stage1/` | Calibrated synthetic/analytic proxies + real PyTorch IRM/UV modules |
| **Stage 2 Kinematics & Retargeting** | Pinocchio, `dex-retargeting` (`DexPilotOptimizer`), OSQP | `stage2/urdf_kinematics.py`, `stage2/sqp_retargeting.py` | Exact single-pass analytical Jacobians + OSQP (`< 5 ms/frame`) |
| **Multi-Engine Physics** | NVIDIA Newton (`warp`) + Isaac Lab, MuJoCo / MJX, Drake (`pydrake`), OpenUSD (`pxr`) | `v2/scene_ir.py`, `v2/backends.py` | Native `.usda`/`.mjcf.xml`/`.drake.sdf` compilers + independent GPU/CPU verification solvers |
| **Stage 3 Corpus & Visual Bridge** | DuckDB, Milvus/Qdrant, NVIDIA Cosmos-Transfer 2.5, Cosmos-Predict 2.5, Cosmos-Reason 2 | `stage3/corpus_index.py`, `stage3/pipeline.py`, `v2/connectors.py` (`Stage3CosmosNIMConnector`) | DuckDB vector search + local geometry-locked renderer + dual IoU/flow/Reason2 audit |
| **Stage 4 Planner & ED** | Gemini, OpenAI, Anthropic, vLLM (Qwen2.5-Coder / DeepSeek / Llama-3), Local WAM Checkpoints | `v2/connectors.py` (`FoundationModelConnector`), `v2/hierarchical_planner.py` | Structured SASH/AMP + GRPO neural designer |
| **Deployable Policy Backbone** | Pretrained VLA / DiT / WAM checkpoints (GR00T / OpenVLA / π0 / Cosmos-Policy) | `v2/connectors.py` (`ActionChunkedVLAWAMPolicy`) | Scratch-trained Action-Chunked Transformer + GRU memory + WAM predictor |
| **Real Robot & Hardware** | ROS 2, Allegro/Shadow/LEAP/Humanoid controllers, GelSight/Digit/uSkin/Xela, ATI NetFT | `v2/safety_and_real2sim.py` (`ControlBarrierSafetyShield`, `RealToSimCalibrator`) | Offline Real-to-Sim log calibration + OSQP CBF safety shield |

---

## 1. Environment & Declarative Integration Manifest

All third-party endpoints, checkpoint paths, and cluster settings live in [`configs/integrations.yaml`](configs/integrations.yaml). Validate your current machine's readiness before editing:

```bash
.venv/bin/python -m tactile_spade.cli check-integrations --integrations-config configs/integrations.yaml
```

Keep API keys in environment variables (never hardcode keys in YAML):

```bash
export NGC_API_KEY="nvapi-..."                  # NVIDIA Cosmos NIM / NGC
export TACTILE_SPADE_LLM_API_KEY="sk-..."       # Frontier LLM / VLM / vLLM endpoint
export AWS_ACCESS_KEY_ID="..."                  # Optional S3 Zarr v3 store
export AWS_SECRET_ACCESS_KEY="..."
```

---

## 2. Distributed Compute & Object Storage (Ray + Slurm + S3/Lustre)

### Installation
```bash
uv pip install --python .venv/bin/python "ray[data,train]>=2.10.0" s3fs
```

### Configuration
1. In `configs/default_pipeline.yaml`, set `compute.ray_enabled: true`.
2. In `configs/integrations.yaml`:
   ```yaml
   compute_and_storage:
     ray_address: "auto"
     object_store_uri: "s3://your-tactile-spade-bucket/store"
   ```
3. Launch across a multi-node Slurm H100/B200 cluster partitioning the three asynchronous pools from Section 7.3 (40% Fast Physics & Regret, 35% Async Cosmos Synthesis, 25% Designer & Student Policy):
   ```bash
   ray start --head --port=6379 --num-gpus=8
   # On worker nodes:
   ray start --address="$HEAD_IP:6379" --num-gpus=8
   ```

---

## 3. Stage 1: Raw Egocentric Video & Perception Checkpoints

### 3.1 High-Throughput Video Decoding (`decord` / `PyAV`)
```bash
uv pip install --python .venv/bin/python decord av opencv-python
```
`Stage1PerceptionConnectorRegistry` automatically detects `decord` → `av` → `cv2` in priority order. Stream decoded `(N, H, W, 3)` RGB chunks + camera intrinsics `K` into `RawVideoStream` (`src/tactile_spade/stage1/hoi_miner.py`).

### 3.2 Camera Odometry (DROID-SLAM / Project Aria MPS)
- **Project Aria / HOT3D:** Load metric closed-loop VIO poses directly into `RawVideoStream.vio_cam_T_world` as `(N, 4, 4) float32` transforms (`HOIClipMiner` automatically consumes `vio_cam_T_world` when provided, bypassing monocular VO fallback).
- **Wild Ego4D video:** Run DROID-SLAM offline on mined clips, align metric scale using the `0.085 m` palm-width prior, and set `stage1_perception.droid_slam_ckpt` in `configs/integrations.yaml`.

### 3.3 Hand & Object 3D Recovery (`HaMeR`, `Grounded-SAM2`, `DINOv2 + OpenCLIP`, `SAM3D/Trellis`, `FoundationPose`)
1. Download model checkpoints into a shared Lustre/local directory (e.g., `/checkpoints/...`).
2. Register paths in `configs/integrations.yaml`:
   ```yaml
   stage1_perception:
     hamer_ckpt: "/checkpoints/hamer/hamer_vit_h.ckpt"
     grounded_sam2_ckpt: "/checkpoints/sam2/sam2.1_hiera_large.pt"
     dinov2_model: "facebook/dinov2-large"
     openclip_model: "ViT-L-14"
     sam3d_trellis_ckpt: "/checkpoints/trellis/trellis_image_large.safetensors"
     foundationpose_ckpt: "/checkpoints/foundationpose/model_best.pth"
   ```
3. Swap the estimator hooks cleanly while preserving the exact Stage 1 contracts:
   - `HaMeREstimator.estimate(clip)` must return `HaMeROutput` with `hand_verts_cam: (T, 2, 778, 3)` in camera frame $\mathcal{F}_c$.
   - `DualPathObjectRecovery.recover_asset(clip, hamer)` accepts DINOv2+OpenCLIP embeddings in `_embed_object_crop` for Path A articulated URDF retrieval and remeshed watertight `V_O = 2048` meshes for Path B.
   - `FoundationPoseTracker.track(clip, asset, hamer)` supplies frame-to-frame `object_T_cam: (T, 4, 4)` priors to EgoPHI.

### 3.4 Tactile Dual-Prior Models (`EgoPHI` & `PressureFormer`)
Register checkpoints under `stage1_perception.egophi_ckpt` and `stage1_perception.pressureformer_ckpt`:
- **EgoPHI (`src/tactile_spade/stage1/models.py`):** 3-iteration Graph-Based IRM (`d=512`, 4 heads) outputting `hand_contact_prob`, `hand_force_mag_raw`, `hand_force_dir_cam`, and object-side contacts/forces.
- **PressureFormer (`src/tactile_spade/stage1/models.py`):** Outputs `128 x 128` canonical right-hand UV maps (`PressureFormerModel.mirror_left_uv` automatically mirrors left-hand UVs).
- **Critical Invariant:** Never feed raw monocular Newtons downstream — `DualPriorTactileFusion` enforces $F_{95}$ normalization into `[0, 1]` and `HumanTactileEpisode.validate()` rejects any unnormalized force tensor.

---

## 4. Stage 2 & v2.0 Multi-Engine Physics Backends

### 4.1 Pinocchio & `dex-retargeting` (AnyTeleop)
```bash
# Pinocchio (recommended via conda-forge or pip `pin`)
uv pip install --python .venv/bin/python pin dex-retargeting
```
- `RobotHandURDFModel` (`src/tactile_spade/stage2/urdf_kinematics.py`) automatically detects `pinocchio` and builds the Pinocchio URDF model alongside its built-in single-pass analytical Jacobian engine.
- `DexRetargetingWarmStartAdapter` (`src/tactile_spade/stage2/sqp_retargeting.py`) explicitly remaps `retargeting.joint_names` into canonical URDF joint index order via `remap_to_canonical_order(...)`.

### 4.2 NVIDIA Newton (Warp) + Isaac Lab + OpenUSD
```bash
uv pip install --python .venv/bin/python warp-lang usd-core
# Install Isaac Lab in your NVIDIA Omniverse / Isaac Sim environment per NVIDIA docs:
# https://isaac-sim.github.io/IsaacLab/
```
Every v2.0 `SceneTaskIR` compiles directly to OpenUSD (`.usda`) via `compile_ir_to_openusd(ir)` with `UsdPhysics` and Newton soft-body/cloth/MPM schemas (`NewtonSoftBodyAPI`, `NewtonClothShellAPI`, `NewtonSurfaceFilmAPI`):
```python
from pathlib import Path
from tactile_spade.v2 import generate_kitchen_dishwasher_scene, compile_ir_bundle

ir = generate_kitchen_dishwasher_scene(seed=42)
bundle = compile_ir_bundle(ir, Path("data/exported_scenes/kitchen"))
# Produces: .usda (Newton/Isaac Lab), .mjcf.xml (MuJoCo/MJX), .drake.sdf (Drake), .ir.json
```

### 4.3 MuJoCo / MJX / MuJoCo Warp (Sim-to-Sim Verification Engine)
```bash
uv pip install --python .venv/bin/python mujoco mujoco-mjx
```
When `mujoco` is installed, `MuJoCoMJXBackend.compile_and_replay(...)` (`src/tactile_spade/v2/backends.py`) automatically loads and validates the compiled MJCF XML inside `mujoco.MjModel.from_xml_string(mjcf_xml)`. Run the **5th Anti-Hacking Layer (Sim-to-Sim Invariance Gate)** to verify cross-engine agreement between Newton/Isaac Lab, MuJoCo, and Drake:
```python
from tactile_spade.v2 import SimToSimInvarianceGate
gate = SimToSimInvarianceGate(max_pos_diff_m=0.02, max_force_rel_diff=0.12, max_drake_emd=0.08)
result = gate.verify(ir, action_sequence)
assert result.passed, result.reason
```

### 4.4 Drake Hydroelastic Contact (`pydrake`)
```bash
uv pip install --python .venv/bin/python drake
```
- `compile_ir_to_drake_sdf(ir)` emits `<drake:compliant_hydroelastic>` XML with `hydroelastic_modulus`, `hunt_crossley_dissipation`, and Coulomb friction parameters.
- Run the weekly 50-grasp calibration harness (`EMD <= 8%`):
  ```bash
  .venv/bin/python -m tactile_spade.cli calibrate
  ```

---

## 5. Stage 3: Vector Databases & NVIDIA Cosmos (Transfer 2.5 / Predict 2.5 / Reason 2)

### 5.1 Scaling the Corpus Index ($\mathcal{C}$) to Milvus or Qdrant
```bash
uv pip install --python .venv/bin/python pymilvus   # or: qdrant-client
```
Set `compute_and_storage.vector_db_provider` and `vector_db_uri` in `configs/integrations.yaml`. Keep DuckDB for structured SQL physics queries (`peak_pressure_kpa`, `peak_shear_normal_ratio`, Feix 33-grasp taxonomy) and mirror the 73-D multimodal embeddings (`compute_multimodal_embedding`) into Milvus/Qdrant for sub-millisecond ANN retrieval over 1M+ clips.

### 5.2 Connecting Live NVIDIA Cosmos NIM / Ray Serve Endpoints
1. Deploy NVIDIA Cosmos containers (`nvidia/Cosmos-Transfer2.5-2B/robot-multiview-control`, `nvidia/Cosmos-Predict2.5-2B`, `nvidia/Cosmos-Reason2-7B`) on your Pool 2 H100 nodes or use NVIDIA NIM cloud endpoints.
2. Export `NGC_API_KEY` and set endpoints in `configs/integrations.yaml`:
   ```yaml
   stage3_nvidia_cosmos:
     api_key_env: "NGC_API_KEY"
     transfer_2_5_endpoint: "http://cosmos-pool.internal:8000/v1/transfer"
     predict_2_5_endpoint: "http://cosmos-pool.internal:8001/v1/predict"
     reason_2_endpoint: "http://cosmos-pool.internal:8002/v1/reason"
   ```
3. `Stage3CosmosNIMConnector.submit_controlnet_job(controlnet_spec)` dispatches the exact Section 5.2 JSON ControlNet weights (`depth: 0.85`, `segmentation: 0.90`, `edge: 0.70`, `vis_blur: 0.25`) asynchronously on Pool 2 (`Stage3CosmosPipeline.submit_async_synthesis`), auditing every returned video with Mask IoU $\ge 0.90$, Optical Flow $\ge 0.90$, and Cosmos-Reason2 $\ge 0.85$ before admitting to $\mathcal{D}_{\text{vis}}$. Rejected clips are automatically logged to `stage3.prompt_tuning_log`.

---

## 6. Stage 4: VLM / Frontier Model / WAM Task-Graph Planners & Trainable Policy Backbones

### 6.1 Connecting a Frontier LLM / VLM / WAM as SASH Planner & SPADE Designer
Any OpenAI-compatible API (vLLM serving **Qwen2.5-Coder-32B**, **DeepSeek**, **Llama-3**, **OpenAI**, or **Gemini** OpenAI-compatibility endpoint) plugs directly into `FoundationModelConnector`:

```yaml
stage4_foundation_and_policy:
  task_planner_and_ed:
    provider: "openai_compatible"
    model_name: "Qwen/Qwen2.5-Coder-32B-Instruct"
    endpoint_url: "http://vllm-ed-pool.internal:8000/v1/chat/completions"
    api_key_env: "TACTILE_SPADE_LLM_API_KEY"
```

Use it directly in Python:
```python
from tactile_spade.v2 import load_integrations_config, TactileSPADEV2Orchestrator

icfg = load_integrations_config("configs/integrations.yaml")
orch = TactileSPADEV2Orchestrator(connector_cfg=icfg.build_foundation_connector().cfg)
report = orch.run_full_v2_demonstration("data/v2_live_run")
```

### 6.2 Loading a Pretrained VLA / DiT / WAM Checkpoint into `ActionChunkedVLAWAMPolicy`
`ActionChunkedVLAWAMPolicy` (`src/tactile_spade/v2/connectors.py`) supports loading pretrained vision/VLM/WAM weights and freezing the vision encoder for fast tactile LoRA/adapter distillation:

```python
from tactile_spade.v2 import ActionChunkedVLAWAMPolicy

policy = ActionChunkedVLAWAMPolicy(proprio_dim=30, action_dim=30, chunk_horizon=16)
missing, unexpected = policy.load_pretrained_backbone("/checkpoints/vla/pretrained_backbone.pt", strict=False)
policy.freeze_vision_backbone(True)  # Fine-tune multimodal transformer, GRU memory, flow chunk head & tactile heads
```

---

## 7. Real-Robot Hardware Deployment, CBF Safety Shield & Real-to-Sim-to-Real Loop

### 7.1 Target Hand & Humanoid URDF Swapping
To target a different robot hand (Shadow Hand, LEAP Hand, custom tactile hand) or full humanoid:
1. Place your URDF with `<tactile_pads>` definitions under `assets/urdf/`.
2. Point `robot.urdf_path` in `configs/default_pipeline.yaml` (or `RobotEmbodimentIR.urdf_path` in `SceneTaskIR`) to your URDF.
3. Stage 2 automatically recomputes the SHA-256 `urdf_hash` and the Sinkhorn OT correspondence matrix $\mathbf{W}_{\text{MANO}\to\text{URDF}}$ once for the new morphology.

### 7.2 Real-Time Hard Safety Shield (`ControlBarrierSafetyShield`)
Wrap **every** physical robot action command inside the OSQP Control Barrier Function (CBF) safety filter before sending joint/impedance commands over ROS 2:

```python
import numpy as np
from tactile_spade.v2 import ControlBarrierSafetyShield, SafetyStateSnapshot

shield = ControlBarrierSafetyShield()
state = SafetyStateSnapshot(
    current_pressure_pa=measured_taxel_peak_pa,
    fragility_ceiling_pa=14000.0,       # e.g., thin cup / ceramic plate
    current_von_mises_pa=tissue_vm_pa,  # surgical tissue monitor
    max_von_mises_pa=15000.0,
    current_rcm_dev_m=rcm_dev_m,        # surgical trocar <= 0.5 mm
    max_rcm_dev_m=0.0005,
    current_zmp_x=zmp_x_m,              # bipedal humanoid support polygon
    zmp_x_bounds=(-0.12, 0.12),
)
safe_cmd = shield.filter_action(raw_policy_action, state)
send_to_robot_controller(safe_cmd.safe_action)
```

### 7.3 Closing the Real-to-Sim-to-Real Loop (`RealToSimCalibrator`)
Whenever a real robot rollout experiences slip, overpressure, or tissue stress, stream the tactile pad + 6-axis wrist F/T telemetry into `RealToSimCalibrator`:

```python
from tactile_spade.v2 import RealRobotRolloutLog, RealToSimCalibrator

calibrator = RealToSimCalibrator()
cal_result = calibrator.calibrate_and_ingest_failure(real_log, current_ir, memory, iteration=k)
# Automatically fits (E_eff, alpha_d, mu_static) to real hardware logs and pushes
# a high-regret dossier into EnvironmentMemory (M) for the next SPADE co-evolution round!
```

---

## 8. End-to-End Verification Commands

```bash
# 1. Audit all core and third-party integrations on this machine
.venv/bin/python -m tactile_spade.cli check-integrations

# 2. Run Phase 0 Drake Hydroelastic Calibration (50 canonical grasps, gate EMD <= 8%)
.venv/bin/python -m tactile_spade.cli calibrate

# 3. Benchmark 4,096-env GPU Compliant SDF Tactile Simulation (gate >= 40,000 steps/s)
.venv/bin/python -m tactile_spade.cli bench-sim --num-envs 4096 --steps 25

# 4. Run full v1.0 Phase 0-4 Closed-Loop Roadmap Audit (all 5 KPI groups + Static DR comparator)
.venv/bin/python -m tactile_spade.cli run-pipeline --output-dir data/roadmap_verification --iterations 6 --num-videos 4

# 5. Run full v2.0 Multi-Domain Demonstration (Humanoid, Multi-Physics, OpenUSD/MJCF/Drake, SASH/AMP, CBF, Real2Sim)
.venv/bin/python -m tactile_spade.cli run-v2 --output-dir data/v2_demo

# 6. Run complete automated unit & integration test suite
.venv/bin/pytest -v
```
