# TactEgo hand pipeline

The [implementation](src/tactile_spade/hand/) takes a synchronized video, object and hand motion capture, optional registered pressure and force estimates, and one tactile URDF. It retargets pad trajectories, replays several position references in native MuJoCo, fits a conditional model of the resulting physical trajectories, and uses forecasts to select tasks for policy learning. It has no hardware interface.

**Evidence boundary.** The local run used the 22-coordinate Allegro model, generated markers and imagery, and a reduced, randomly initialized Diffusers Cosmos transformer. NVIDIA denied access to the pretrained checkpoint. Separate tests exercised adapter gradients with a small, locally serialized transformer and video VAE. The [results](experiments/hand_seed7.json) establish an executable research workflow. They do not validate pretrained performance, absolute human pressure, robot sensor calibration, free-object dexterity or continual learning.

## Paired feedback curriculum

Start with the [packaged study](README.md#quickstart) or use the [feedback training guide](HYBRID_DESIGN.md) after registration. The guide documents sensor response fitting, the two-decision actor, measured curriculum progress, independent evaluation, replay verification and synchronized rendering. The [five-arm comparison](experiments/paired_seed17.json) uses a separate learner seed from the original hand pilot. Both use the same capture. The rest of this runbook describes the shared data contract and single-decision pilot commands.

## Install and reproduce

Use a Python environment with FFmpeg and ffprobe on PATH. The commands below assume an activated environment. The local URDF is outside version control. Supply its path explicitly. Use a fresh directory per run. A run writes checkpoints, trajectories, input hashes and model outputs.

```bash
uv pip install ".[hand,dev]"
python -m pytest tests/test_hand_pipeline.py
tactego-hand demo --urdf assets/urdf/allegro_hand_v4_tactile.urdf \
  --device cuda --steps 240 --rounds 3 --seed 7 --out data/hand_run
tactego-hand audit --session data/hand_run/session --base tiny \
  --checkpoint data/hand_run/loop/world.pt --out data/hand_audit
tactego-hand curriculum --session data/hand_run/session --base tiny \
  --resume data/hand_run/loop --rounds 1 --sampling-steps 2 --out data/hand_restart
```

The demo writes an actual FFV1 video container and a 120 Hz marker sidecar, then reads them through the same file interface as other captures. The rendered dots represent pad markers. No human data was used. Omit `--device cuda` for CPU. For a quick wiring test use six updates and one round. In a source checkout with dependencies installed, `PYTHONPATH=src python -m tactile_spade.hand` is the equivalent module entry point.

### Bring a recorded clip

```bash
tactego-hand prepare --video recording.mkv --mocap recording.npz \
  --urdf hand.urdf --frames 300 --out data/session_001
```

Use one time-synchronized, rigid box interaction per segment. Set zero at the first displayed video frame and correct clock offset and drift before export. The segment should begin at a physically clear reset. `--frames` bounds the input read. The default is 300. The reader uses exposure PTS, letterboxes RGB to 192 × 192, and takes the most recent frame at each 30 Hz command boundary. It interpolates motion and object poses onto that clock. It rejects gaps over 55 ms and clips with fewer than six synchronized samples. For the curriculum and paired audit provide 12–48 commands, corresponding to 13–49 synchronized frames. Longer recordings can supply training windows.

The sidecar is an unpickled NumPy archive. Use SI units, column-vector rigid transforms and Unicode names. M is the number of mocap samples, P the number of observed pads, J the number of independent URDF joints. The [generated example](src/tactile_spade/hand/fixture.py) constructs these arrays.

| Key | Shape | Meaning |
|---|---|---|
| `time_s` | M | Strictly increasing seconds relative to video start |
| `pad_names` | P | Unique names from the URDF's tactile pad extension |
| `markers_m` | M × P × 3 | Human skin landmarks corresponding to those pads in the mocap coordinate system. Resolve skeleton conventions, glove-to-skin offsets and anatomical correspondence upstream |
| `confidence` | M × P | [0,1] reliability. Supply finite placeholders for unavailable entries with zero confidence. A missing whole hand invalidates the window |
| `mocap_from_object` | M × 4 × 4 | Object to mocap transform. The first synchronized object orientation defines the fixture axes |
| `center_m`, `half_m` | 3 each | Reset center in the robot base frame and positive half-extents of the equivalent box. The slider and face normal use +x, lever rotation uses +y |
| `q0` | J | Initial IK seed in URDF order. Prismatic coordinates use metres and revolute coordinates radians. The first fitted pose initializes simulation |
| `load_rel` | M × P, optional | Relative salience in [0,1] from registered human measurements or inference. Omit when using the dense format |

**Optional dense human fields.** Supply all five arrays below instead of `load_rel`. They must already use the same motion clock and hand surface. The adapter samples the UV image at the hand vertices, averages relative pressure and force magnitude, weights by contact probability and takes the largest weight per mapped marker. This is a search prior. Preserve original estimator provenance and units outside the archive. Without either input the code uses distance to the registered box as a low-information prior. There is no automatic inference from the published [EgoPressure](https://yiming-zhao.github.io/EgoPressure/) or [EgoPHI](https://arxiv.org/pdf/2608.13014) checkpoints.

| Key | Shape | Meaning |
|---|---|---|
| `uv_rel` | M × H × W | Relative pressure in [0,1] |
| `vertex_uv` | V × 2 | Normalized column and row, origin at top left |
| `vertex_contact` | M × V | Contact probabilities |
| `vertex_force_rel` | M × V × 3 | Relative force vectors, norm at most one. The current prior uses magnitude only |
| `vertex_to_marker` | V | Integer index in `pad_names`, or −1 for unused vertices. Each marker requires at least one mapped vertex |

The retargeter fits pad centers using analytical Jacobians, contact-weighted surface anchors, a temporal penalty, joint bounds and velocity boxes. It rejects a weighted RMS marker error over 12 mm for any frame. This engineering tolerance is provisional. Unsupported input conventions require a registration adapter. This path does not estimate camera calibration, reconstruct a human skeleton, infer absolute load from RGB or run a general collision-aware inverse dynamics optimizer.

### Hand and drive contract

The tested Allegro configuration includes six driven wrist coordinates and 16 finger joints. The first three wrist slides have linear forces in N. Rotary coordinates have effort in N·m. The native compiler accepts topologically ordered independent slides and hinges, a noncolliding root, box, sphere, capsule or cylinder collisions and explicit diagonal inertia. The five virtual wrist intermediates receive small nominal inertias where missing. Fixed, mimic, tendon, mesh-only and multi-root descriptions require conversion first. Match the tactile extension and joint order of the designated robot. An illustrative single pad looks like this.

```xml
<tactile_pads grid_h="8" grid_w="8">
  <pad id="0" name="index_tip_pad" link="index_tip" region="distal_index"
       origin="0.012 0 0.012" normal="1 0 0" size="0.018 0.018"/>
</tactile_pads>
```

IDs must be contiguous from zero. Normals point outward. The pad area divided by grid count gives nominal area per taxel. The model has 9,216 scalar slots per step and uses 3J + 31 + 8N of them for N taxels. A different hand needs its own training and checkpoint. Checkpoint restore verifies the URDF digest.

The position servo uses unit transmission, gravity compensation and assumed gains and damping. The simulator steps at 960 Hz with 32 substeps per command. Hand self-collision is disabled. The only external contacts are against a spring-mounted box on a slide or lever. The signed force on the object and its COM moment include uncovered contacts. A point within 3.5 mm of a compatible taxel is assigned to the nearest one on the link. The code retains other forces in the object wrench. Check coverage in the raw ledger before fitting a new hand. This is a point-force reconstruction, with no measured compliance, delay, hysteresis, sensor gain, noise or skin calibration. Gravity compensation and the assumed driven wrist restrict the interpretation of effort.

### Train and forecast

Use an authorized Diffusers directory for [NVIDIA Cosmos-Predict2-2B-Video2World](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World). The loader reads only local files and expects `transformer/` and `vae/` with `config.json` and `diffusion_pytorch_model.safetensors` in each, plus `scheduler/scheduler_config.json`. It checks the Predict2 channel and patch layout and hashes all five files. The local access attempt used revision `f50c09f5d8ab133a90cac3f4886a6471e9ba3f18`. The real checkpoint, its memory requirements and convergence remain unverified. Explicit `--base tiny` selects the random test configuration.

```bash
BASE=/absolute/path/to/authorized/Predict2
tactego-hand train --session data/session_001 --base "$BASE" \
  --device cuda --steps 240 --horizon 12 --seed 7 --out data/fit_001
tactego-hand predict --session data/session_001 --task press \
  --base "$BASE" --checkpoint data/fit_001/world.pt --device cuda \
  --start 4 --horizon 12 --sampling-steps 8 --out data/prediction_001.npz
```

Pass more directories after `--session` to train on several recordings of the same hand. Split by physical capture, operator and object before deriving variants. The trainer cycles task families and motion branches, samples overlapping windows and retains a bounded cache of sessions and derived trajectories. Each update uses one window. It currently has no sharded distributed trainer. Treat 240 updates as a smoke-test setting.

`--start` indexes the command interval after the latest observed state. The model receives five past or current RGB exposures from the **human demonstration**, current simulated hand state and pressure, task and scene parameters and the specified future position commands. For an intervention supply `--actions alternative.npy` with H × J compliant position targets. The reference commands are otherwise taken from the session. Forecasting requires a known prefix and commands. The model cannot yet act as a video-only estimator on an unregistered clip or as a deployed robot-camera policy.

The [network](src/tactile_spade/hand/cosmos.py) uses the Diffusers Cosmos transformer with a frozen Wan video encoder in checkpoint mode. It adapts query and value projections in self-attention and cross-attention at rank eight and updates the output projection and conditioning heads. It replaces text conditioning with command, task and tactile inputs. The reduced test configuration uses a learned video convolution. Flow matching generates mechanical fields in future latent slots with a conditional mean, Gaussian reference path and learned correction. Joint targets encode tracking errors about the commanded references. A learned contact score gates pressure, taxel force and correspondence. It is an uncalibrated classifier. No future RGB synthesis or native Cosmos Policy action decoder is trained here.

| Forecast array | Shape for a horizon H | Interpretation |
|---|---|---|
| `accepted`, `q`, `qd`, `effort` | H × J | Clamped reference, forecast position and velocity at interval end, mean simulated drive effort |
| `pressure`, `peak`, `contact_score` | H × N | Interval mean and peak normal pressure estimates in Pa, contact score |
| `taxel_force`, `anchor` | H × N × 3 | World force on object in N and estimated contact point in box coordinates normalized by half-extents |
| `vertex_force`, `graph_n` | H × 8 × 3, H × N × 8 | Force at eight box corners and trilinear taxel-to-corner normal loads. The row sums equal predicted pressure times nominal area |
| `wrench`, `task_axis` | H × 6, H × 1 | World hand-on-object force and COM moment in N and N·m, slider travel in m or lever angle in rad |

A dense graph of interpolated loads cannot certify patch identity, rolling or slip. The point ledger retains both material anchors. The wrench head is independent and can disagree with the field integral. Inspect closure explicitly. There is no promotion of predictions into actuator inputs or verified labels.

### Run the learner and audit it

```bash
tactego-hand curriculum --session data/session_001 --base "$BASE" \
  --checkpoint data/fit_001/world.pt --device cuda --rounds 3 --out data/loop_001
tactego-hand curriculum --session data/session_001 --base "$BASE" \
  --resume data/loop_001 --device cuda --rounds 1 --out data/loop_002
tactego-hand audit --session data/session_001 --base "$BASE" \
  --checkpoint data/loop_002/world.pt --device cuda --out data/audit_001
```

Each round tests three families. **Press** requires spring displacement throughout the final command. **Release** requires displacement followed by return near rest without late contact. **Turn** uses a revolute lever and a 40 mm effective arm. The provisional travel threshold is 4 mm, the return tolerance 1 mm and the bound on resultant hand force 12 N. These fixture predicates are unsuitable for hardware protection. They do not enforce peak pressure or prevent internal squeeze.

At the midpoint of the motion the actor observes true simulated proprioception and touch and the public goal. It chooses one of five bounded variations of a known demonstration. The designer simulates a prefix for each candidate and uses a sampled task-axis forecast, family memory and a 20% random reserve to select a physical variant. It searches the action library for a success witness and reruns the same policy with a privileged logit bias using the same sampling draw. Unresolved cases give no policy gradient. The learner updates only from the blind action's log probability. It refits the world model on native trials, including failures, and checks development tasks with held-out parameters. Progress is a before/after diagnostic, without a matched learner fork in this hand experiment.

`round-*.json` contains scores, selection probabilities, action likelihoods, hints, verdicts and losses. `learner.pt` and `world.pt` are a pair. Resume with the same session and base. Cross-device resumes can change random streams. The audit executes hold and return from identical prefixes and compares forecast changes under shared noise. It reports errors separately for loaded taxels and the entire field, a zero-pressure baseline, contact IoU above 1 kPa, linear and rotational effort, six-axis loads and force closure.

The current loop is episodic contextual-bandit RL with bounded motion choices. It has one learned decision per episode. Multiple fingers are simulated, but the generated test excites primarily the index tip. Multiple decisions with live feedback, independently instrumented robot traces, in-hand reorientation and free-object grasping remain future experiments.
