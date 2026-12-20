# Paired tactile feedback and environment design

[Quickstart](README.md#quickstart) · [Registration and URDF contract](HAND_PIPELINE.md#bring-a-recorded-clip) · [Research analysis](thesis_review.md#paired-feedback-redesign)

The repeatable unit of this experiment is **a pair of scenes with the same instruction and different physical responses**. Every motion pair has an executed outcome. This makes it possible to measure what a goal-only policy could achieve, whether a probe reveals a useful difference, and whether selecting a task changes subsequent performance. All executions use a constrained slider or lever and the same hand as the input session.

## Train on a prepared session

Install `.[hand,dev]` and make FFmpeg and ffprobe available. Start from `tactego-hand prepare`, `study/session` or `demo/session`. Set `SESSION` to that directory. This example uses the local Allegro pilot. A paired program requires 20–48 commands after registration, or 21–49 frames at 30 Hz. Segment longer recordings around an interaction with an approach in its first half. The probe, geometry, displacement limits and loading band are specific to this fixture. An arbitrary clip may have no achievable path.

```bash
SESSION=data/hand_smoke/run/session
RUN=$(mktemp -d)
echo "$RUN"
BASE=tiny
DEVICE=cuda
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
tactego-hand train --feedback --session "$SESSION" --steps 240 --horizon 12 \
  --seed 7 --base "$BASE" --device "$DEVICE" --out "$RUN/fit"
tactego-hand design --session "$SESSION" --base "$BASE" \
  --checkpoint "$RUN/fit/world.pt" --rounds 8 --seed 17 --device "$DEVICE" \
  --arm guided --out "$RUN/guided"
tactego-hand evaluate --session "$SESSION" --checkpoint "$RUN/guided" \
  --out "$RUN/test"
tactego-hand audit --session "$SESSION" --base "$BASE" \
  --checkpoint "$RUN/guided/world.pt" --sampling-steps 8 --seed 7 --out "$RUN/audit"
# Forecast the second half of the 24-command Allegro pilot on CPU.
tactego-hand predict --session "$SESSION" --base "$BASE" --task press \
  --checkpoint "$RUN/guided/world.pt" --start 12 --horizon 12 --seed 7 \
  --sampling-steps 8 --out "$RUN/press_forecast.npz"
```

The [forecast fields](README.md#reading-a-forecast) include a `prediction_only` flag in the standalone NPZ. Change `--start` and `--horizon` to fit shorter sessions. Use `DEVICE=cpu` to run without a GPU. Replace `BASE` with an authorized local Predict2 directory for the [adapter path](HAND_PIPELINE.md#train-and-forecast). The published local results use `tiny`. Use a consistent base through training and audit. `train` accepts multiple session directories from one hand. `design` conditions on one registered reference. Split by operator, capture and physical instance before branching. The scenario split inside this experiment only varies fixture parameters.

To run the pipeline on a clean installation, the [bundled probe study](README.md#quickstart) generates RGB and motion capture, prepares the session, trains a version 3 model and launches the designer. It uses the same seed for the fit and curriculum. The two-stage commands above allow the seeds to differ. The earlier `demo` and default `train` retain version 2 behavior. `design` can upgrade a version 2 fit by adding randomly initialized feedback modules. Prefer an explicit `train --feedback` for controlled comparisons.

## What a round executes

1. **Propose.** [The compiler](src/tactile_spade/hand/programs.py) pairs a softer and a stiffer fixture, with ±2% jitter. The pair shares a gap of 0.8–1.2 mm, friction of 0.43–0.77 and the disturbance schedule. Defaults are 26 and 46 N/m on the probe and 38 and 128 N/m on the hand, in equivalent linear units. Use `--stiffness SOFT STIFF` to change the pair. At round zero, both slider and lever have hold programs. Each subsequent round unlocks one more ending per fixture, first release, then recovery and hold, then recovery and release.
2. **Screen.** [A small neural network](src/tactile_spade/hand/designer.py) scores each scene and action pair before simulation. It estimates success, initial regulation, overload, exposure, minimum terminal normal load and terminal pressure peak. A seventh output estimates the offline world's forecast peak on sampled unhinted paths. The sampler estimates success and overload under the last stored action distribution for that family, initially uniform. It favors intermediate success, signed hint advantage, measured gain and low visit counts, penalizing cost, unresolved pairs, overload and peak disagreement. A 20% uniform mixture preserves exploration. Once a family has passed both development scenes, another mixture assigns 20% to the least recently visited passing family. The remaining uniform component then has 16% weight.
3. **Execute.** [MuJoCo branches](src/tactile_spade/hand/native.py) share an integrated approach up to the halfway point. The first action chooses nominal motion or a ramp toward 1.35× displacement. A recovery program applies a signed 0.18–0.24 N equivalent pulse for one command, with a 40 mm lever arm for turn. A matched no-pulse continuation must differ by at least 0.1 mm at the boundary. The second action uses fresh feedback and chooses nominal, deeper or withdrawal motion, including blending, rate limits and three terminal settling commands. All six combinations run from their own parent state. `--workers` parallelizes independent CPU slots.
4. **Judge.** During all 32 solver ticks of the last command of the first stroke, require at least 1.5 mm equivalent travel and 0.33–0.59 N compressive normal load. Hold repeats the same criterion. Release requires zero load and return within 1 mm of rest. Normal load includes uncovered contacts. A peak resultant above 12 N or modeled pressure above 600 kPa fails the path. These thresholds are synthetic diagnostics chosen on the demonstration. Exposure checks establish perturbation, with no evidence of actual slip.
5. **Check feasibility and information.** Require at least one successful path on each side, disjoint sets of successful paths and a measured difference above 25 mN in initial summed pad load. Only informative pairs contribute policy examples. Keep the other outcomes for model fitting and diagnosis. An unresolved pair may need a new motion library. A probe difference alone cannot identify which sensing channel a policy will need.
6. **Teach and measure.** [The policy](src/tactile_spade/hand/agent.py) sees the public instruction, decision phase, prior action, joint state and summaries of recent pad load, location, peak and availability. Goal-only and proprioceptive policies start at identical weights with different observation masks. Hinted play adds 2 to the logits pointing toward a witnessed path and uses the same random draws as unhinted play. The signed success gap is a sampling diagnostic. For policy training, back up 0.8 times terminal success plus 0.2 times initial regulation without overload, with entropy temperature 0.15. Project both phase distributions with six optimizer steps and rehearse the most recent informative pair per family.
7. **Measure progress against an alternative.** [The learner fork](src/tactile_spade/hand/design.py) copies both weights and optimizer moments. It practices a uniformly selected skipped pair with the same rehearsal archive. Compare its development results with the primary learner on the selected family and subtract additional forgetting averaged over the other seven families. The reference trial also measures proposal error outside the selected set. Development is reused for adaptation. Only `evaluate` constructs the separate test stream.
8. **Refresh the models.** With the world still frozen, predict the second stroke of each sampled unhinted trajectory at its decision boundary. Log errors, then refit on both strokes using executed targets. Update the compact model on all twelve primary paths, with auxiliary peak supervision only on the two sampled paths. Record the behavior probabilities, progress, signed gap, cost and route for the next round. These updates never overwrite measured outcomes.

## What each checkpoint contains

| Artifact | Contents |
|---|---|
| `fit/world.pt` | Base identity, URDF digest, version and trainable model parameters. Version 3 adds a recurrent encoder for up to five past touch and velocity frames, availability fraction, scheduled external load and temporally masked attention. |
| `guided/round-i/round.json` | Candidate programs, selection probabilities, sampled paths, paired draws, actual outcomes, skipped-scene errors, development scores, losses, teacher diagnostics and hashes of primary trajectory segments. |
| `guided/round-i/slot-*.npz` | Each executed primary edge once, including controls, external loads, native state, pressure, ragged contacts, wrench and compiled model. The alternative has summary outcomes only. |
| `guided/design.pt` and `guided/world.pt` | Actor weights, event model, optimizers, RNG state, rehearsal, history, configuration and digest of the paired world checkpoint. Save happens at the end of a successful invocation. |
| `guided/development.json` and `guided/result.json` | Scenario ceilings, per-round profiles, family memory, measured duration and native tick budgets. |
| `test/test.json` | Separate parameter draws and deterministic goal, proprioception, tactile and swapped-tactile outcomes for each scene. `promoted` remains false. |

Resume to a fresh directory with the same session, base, device, engine, seed, sampling arm, stiffness and sensor profile. `--rounds` counts additional rounds. The output references the previous checkpoint by digest. Retain earlier folders for their raw branches.

```bash
tactego-hand design --session "$SESSION" --base "$BASE" --device "$DEVICE" \
  --resume "$RUN/guided" --rounds 4 --seed 17 --arm guided --out "$RUN/continued"
```

## Compare curricula

Run this repository script from the same initial fit. On the bundled one-axis probe, append `--stiffness 26 46`. The local hand study used the defaults below.

```bash
python experiments/paired_design.py "$SESSION" "$RUN/fit/world.pt" "$RUN/compare" \
  --base "$BASE" --device "$DEVICE" --seed 17 --rounds 8 \
  --arms guided uniform stratified frozen regret
```

The five rules share candidate families, optimizer schedules and model fitting. Uniform resamples physical parameters each round. Stratified cycles over the available families. Frozen reuses the same seeded proposal draw at each expansion level. Regret uses the positive part of the last signed gap. Guided combines the terms described above. Frozen is a fixed proposal control, with no offline search for an optimal static distribution. The different disturbance choices can change native ticks. Compare `comparison.json` with [the archived study](experiments/paired_seed17.json). Use multiple capture groups and seeds for inference. The archived comparison cannot distinguish the contribution of the world model from the other guidance terms.

## Sensor response and independent validation

By default observed pressure equals simulated pressure. To identify a shared gain, first-order lag and integer delay, provide two independent NPZ recordings. Each contains a scalar `urdf` string matching the session digest, `time_s[T]` on the 960 Hz clock and `reference_pa[T,N]` and `reading_pa[T,N]` in URDF taxel order. Use at least 64 finite samples with changing reference loads. Begin unloaded. Vary contacts, load rates and locations across recordings. Reusing an identical pair of arrays is rejected.

```bash
tactego-hand calibrate --session "$SESSION" --fit load.npz --validation held.npz \
  --max-delay 8 --out "$RUN/calibration"
tactego-hand design --session "$SESSION" --base "$BASE" --device "$DEVICE" \
  --checkpoint "$RUN/fit/world.pt" --sensor "$RUN/calibration/sensor.json" \
  --rounds 8 --seed 17 --out "$RUN/response"
```

Review `validation.json` against the identity response. A profile may also include `disabled`, a list of pad indices. The observation operator filters the full history on each branch. Native pressure and event thresholds are unchanged. The regression test recovers a known synthetic transfer function. This leaves spatial response, crosstalk, hysteresis, compliant mechanics and shear unvalidated.

## Verify a trajectory and render its physical states

```bash
tactego-hand export --session "$SESSION" --design "$RUN/guided" \
  --round 0 --slot 0 --path 4 --out "$RUN/trajectory"
MUJOCO_GL=egl tactego-hand export --session "$SESSION" --design "$RUN/guided" \
  --round 0 --slot 0 --path 4 --camera camera.npz --out "$RUN/views"
```

Path index is `3 × first + second` in the action order above. Slot zero is the softer scene. The export re-executes the branch and checks each saved segment, model, source, digest and verdict. `trajectory.npz` contains command-rate targets, observed pressure, sensor availability, times and contact points indexed by native ticks. The optional rendering pass uses the verified command-end poses without advancing dynamics again. Run it separately from training.

Supply `camera.npz` with `world_from_camera[H,4,4]` in metres, optical +Z forward and +Y down, scalar `vertical_fov_deg` and `time_s = arange(1,H+1)/30` including the three settling commands. Use a working MuJoCo rendering backend. `views.npz` contains 192 × 192 RGB, depth in metres and segmentation IDs with a digest of the parent trajectory. The renderer requires visible object pixels somewhere in the sequence. These are native simulator views. Learned appearance transfer, camera calibration and real-view performance are separate experiments.
