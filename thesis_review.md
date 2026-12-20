# TactEgo-SPADE | Robotics research thesis review

**VP of Robotics Research · 19 December 2026 · Architecture and simulation cost review**

[Design specification](TactEgo_designer_spec.md) · [Forecast accuracy](#which-quantities-did-the-model-actually-learn) · [Compute comparison](#where-the-compute-goes) · [Model design](#the-model-i-would-train) · [Continual RL](#from-recursive-selection-to-continual-capability) · [Reproduction](#reproduce-the-new-controls) · [Original repository audit](#baseline)

## Paired feedback redesign

**Decision after implementation, 19 December 2026.** Keep native contact dynamics and share the state at each decision. Retain the generative model as a testable offline predictor. Fund the next experiment in sensing and identification before expanding model size. The new experiment establishes that feedback can raise the attainable score. It leaves open whether tactile sensing adds information beyond joint tracking and whether world-model guidance earns its compute cost.

The [implementation guide](HYBRID_DESIGN.md) describes the current execution path. The earlier investment memo and results below refer to the single-decision implementation at the time of that audit. Its prefix repetition, noncausal conditioning and travel-only ranking motivated three changes.

| Earlier failure | Implemented change | Remaining risk |
|---|---|---|
| One action per goal achieved the same ceiling as full scene knowledge | Compile hidden stiffness pairs with incompatible successful paths. Require a witnessed success on each side and a distinguishable probe for policy credit. Introduce a new observation and decision after regulation or perturbation. | The servo itself reveals stiffness through tracking error. Observation noise, actuator delay and morphology are fixed. |
| Touch bypassed the contact classifier and later commands influenced earlier samples | Encode touch history, availability and velocity before the contact decision. Mask temporal self-attention and future command keys. Penalize discrepancy between summed vertex forces and resultant force at the model center. | Common-noise suffix invariance on a fixed horizon tests one causal property. It cannot establish correct counterfactual dynamics. The joint sample can still violate mechanics. |
| Selecting by travel discarded contact events and repeatedly integrated the approach | Rank with a small event model, share simulator decision states and score complete solver histories. Measure current-policy risk on both the selected pair and one randomly skipped alternative. | The risk estimate uses stale family action probabilities. Disagreement between two learned pressure outputs is uncalibrated. Both outputs can fail together. |
| Before/after scores confounded selection with optimizer updates | Fork policy and optimizer, train a reference on a skipped pair, subtract additional forgetting, reserve a separate evaluation stream and log selection probabilities. | A single alternative per round is noisy. Sampling from skipped pairs conditions the control on the selected candidate. Family gains describe local decisions, not a long-run treatment effect. |

### What the new feedback experiment establishes

The [first paired run](experiments/paired_initial_seed7.json) identified collapse toward holding. It solved eight of sixteen guided test scenarios and failed the release families. I separated the policy outputs by decision phase and used finite-horizon entropy-regularized Bellman backups over all executed paths. Rehearsal retains the latest informative pair per family. The [subsequent comparison](experiments/paired_seed17.json) uses a fresh learner seed and different physical draws. The two runs cannot isolate the effect of the optimizer change. All five current arms use the same revised learner and the same 240-update initial fit.

On the 16 test scenes, every pair was informative. The best response indexed by instruction alone achieved **8/16**. Choosing a separate response for each hidden physical state allowed **16/16**. This is the headroom absent from the original experiment. The guided tactile policy reached that ceiling. Exchanging pressure histories between the two scenes at matched action histories reduced its score to **0/16**. Those inputs can be inconsistent with the observed joint trajectory. The intervention establishes reliance on the channel, with no guarantee that an actual sensor change would produce the same loss. A separately trained proprioceptive policy achieved **16/16**. The next test should quantify how accurately each observation channel decodes required action before the first choice. Include sensor noise, encoder resolution and delay from recorded devices. Require an incremental advantage of adding touch at a common deadline.

| Rule | Development successes after rounds 0 through 8, out of 16 | Mean across snapshots | Final test with touch | Training wall time, s |
|---|---|---:|---:|---:|
| Guided | 3, 8, 8, 12, 9, 10, 16, 12, 15 | 10.33 | 16 | 33.95 |
| Uniform | 3, 8, 8, 12, 13, 8, 14, 10, 14 | 10.00 | 12 | 32.96 |
| Stratified | 3, 8, 8, 10, 12, 11, 16, 14, 15 | **10.78** | 15 | 33.06 |
| Frozen proposals | 3, 8, 8, 12, 12, 8, 13, 10, 12 | 9.56 | 14 | 32.68 |
| Positive hint regret | 3, 8, 8, 12, 13, 8, 14, 10, 14 | 10.00 | 12 | 32.74 |

The clock starts inside the designer and includes development construction, model updates, reference branches and checkpoint writes. Initial fitting and final test execution are excluded. Each arm incurred 39,424 development and 39,424 test solver ticks separately from the 78,976–79,104 training ticks. The 16 development trees are built once per invocation, with policy evaluation then using the stored transitions. Training times are single observations. Every arm fits the models, so differences in those times cannot estimate the cost of removing the teacher. Guided training lost four development successes immediately after reaching 16. Stratification led on mean development score. There is no evidence yet of durable superiority, structural task invention or transfer across demonstrations.

### The forecasting problem remains open

The guided selector's mean absolute error in expected success was **0.390** on selected pairs and **0.288** on the skipped controls across eight rounds. The target is the exact expectation under the current unhinted policy over the executed tree. This error combines model error with the gap between current policy probabilities and the stored proposal distribution. The larger selected error could reflect selection itself. Retain random audits and compare with a constant predictor and a simple empirical family average.

The [post-loop command audit](experiments/paired_world_seed17.json) reruns the original six correlated hold and return paths at a separate fixture setting with common sampling noise. This is a mechanical forecasting test distinct from the 16 feedback scenarios. Return changed the predicted endpoint by −1.294, −1.306 and −1.283 mm for press, release and turn. The native effects were −5.747, −5.747 and −5.586 mm. The model captured the direction and only about 23% of the magnitude.

| Mean of six branch metrics | Feedback model |
|---|---:|
| Linear and angular position MAE | 0.346 mm and 0.00466 rad |
| Linear and rotary drive effort MAE | 0.345 N and 0.0147 N·m |
| Pressure grid MAE versus all-zero baseline | 94.31 versus 64.05 Pa |
| MAE on simulated loads above 1 kPa | 15.68 kPa |
| Contact IoU at 1 kPa | 0.316 |
| Hand-on-object force and moment component MAE | 0.0951 N and 0.000951 N·m |
| Predicted vertex sum versus predicted resultant component MAE | 0.0964 N |

The discrepancy between predicted forces is as large as the error against the native resultant. This rules out treating the independent heads as interchangeable sources of physical labels. A shared contact measure with explicit uncovered loads and quadrature for the wrench is the next representation to test. Keep an independent sensor model and an independent resultant estimate for diagnostics. The prior model had lower grid error and higher contact IoU on this audit. Different online exposures and learner schedules prevent attributing the tradeoff to temporal masking alone.

### Where the redesign saved time

The [replay comparison](experiments/paired_cost.py) times six paths on each of two development scenes. Both modes include one compile and reset per tree. Independent execution starts each path at the initial state and repeats the matched no-pulse check for every disturbed path. Shared execution integrates each common edge once. Run order alternates, with one warmup and five timed trials per mode. Outside the timed region the script checks exact array equality for every field of the joined trajectories, including contacts, and exact agreement of all verdict dictionaries. All 12 paths agreed on every repetition. The [raw measurements](experiments/paired_cost_seed17.json) apply to CPU MuJoCo 3.3.7 and this 22-coordinate fixture.

| Program | Solver ticks, independent → shared | Median tree time, independent → shared | Ratio |
|---|---:|---:|---:|
| Soft slider, hold | 5,184 → 2,496 | 1,108.68 → 558.16 ms | 1.99× |
| Stiff lever, pulse then release | 5,376 → 2,432 | 1,139.69 → 542.35 ms | 2.10× |

The savings come from eliminating repeated work. There is no change to the dynamics law, precision or pressure calculation. This benchmark excludes fitting, rendering, disk persistence and selection. A policy that executes one path cannot claim the same benefit. Full enumeration scales exponentially in decision depth. For a longer horizon, retain only selected branches plus random audits, track missed feasible solutions, and compare against a fixed budget of native search. Require lower total time per retained skill before replacing any branch with an imagined one.

Reproduce the five-arm run and audit using the [paired runbook](HYBRID_DESIGN.md). For the timing comparison use the same Allegro `SESSION` and fresh output path.

```bash
python experiments/paired_cost.py "$SESSION" "$RUN/paired_cost.json" --repeats 5
```

### Scope of the implementation

The current physical grammar composes press or turn with hold or release and an optional disturbance. It changes native loads and contact requirements. It cannot generate a new asset, independent finger gait, free grasp, insertion or deformable contact. Robot feedback comes from simulation. The vision condition still comes from the registered human demonstration. The export path can render aligned native views for later training. No pretrained NVIDIA weights, calibrated skin, independent hardware outcomes or asynchronous appearance transfer entered these scores. A first-order response fit on synthetic data establishes an interface for measurement. Physical credibility remains contingent on independent recordings. The original audit below preserves prior baselines and the broader engineering plan.

## Investment decision on joint generation and simulation cost

**Fund the action-conditioned contact model and the environment-design experiment. Use native dynamics for training rollouts and cached native travel for the present screen. Test a compact event predictor before scaling Cosmos adaptation.** The hand model already samples joint motion, drive effort, pressure, force and wrench together. It has yet to show that those outputs predict the right intervention, that touch changes which action is needed, or that learned screening saves compute at equal learning quality.

I compared the [design specification](TactEgo_designer_spec.md), [original audit](#baseline), [hand pilot](#designated-hand-implementation-and-intervention-audit) and current execution paths. I then ran two new controls. The [scene sweep](experiments/hand_design_seed7.json) exhausts every allowed motion for every candidate from the three archived rounds. The [pressure and forecast comparison](experiments/hand_pressure_seed7.json) tests a cheaper sensor readout and re-scores the pilot against simple baselines. The earlier sections below remain a dated record. The specification predates the local Allegro run. Its proposed instrumented hand, calibrated skin, structural designer and independent physical evaluation are still outstanding.

| Decision | Evidence affecting the decision |
|---|---|
| Can the model generate motion and tactile fields together? | Yes, conditionally. The command is supplied. Realized state, ideal drive effort, pressure, taxel forces, coarse contact geometry and wrench are sampled together. Their agreement is incomplete |
| Do these environments require tactile reasoning? | A fixed response per public goal solves **21 of 27** proposed scenes. All five motions fail on the remaining six. Even a policy with perfect knowledge cannot improve the binary score within this library |
| Is the forecast useful for the current designer? | The frozen sampler identified the most challenging physical setting by travel margin in **11 of 45** comparisons. Always choosing the stiffest setting got **21 of 45**. This comparison isolates travel ranking from memory, exploration and policy learning |
| Does it reduce simulation cost? | For a 400 ms continuation from an existing state, the reduced two-step model took **13.52 ms**. Native travel alone took **6.95 ms**. Native dynamics with a Python pressure readout took **48.38 ms**. The crossover depends on which output the consumer needs and how much error it tolerates |
| Is this continual dexterous RL yet? | The hand learns one choice at the midpoint of a stored motion. The designer reweights physical settings. Neither can introduce a new grasp, recovery transition or controller during an episode |

### The overlooked experiment is whether the task needs touch

The [hand curriculum](src/tactile_spade/hand/learning.py#L132) proposes three combinations of stiffness and initial separation per goal with randomized friction. It selects one, tests a blind action and searches only until it finds a successful witness. Thus the archived learning curve cannot tell us the complete set of actions that would have worked. I reconstructed all 27 candidates from `round-0.json` through `round-2.json` and executed the [five modes](src/tactile_spade/hand/commands.py) in each. All 135 executions used the native evaluator. The nine logged blind verdicts reproduced. I checked the prefix against each full replay and the cached branch's 12 object coordinates against the full trace to absolute tolerance $10^{-12}$ in the native coordinate.

| Public goal | 45 N/m, 0 mm gap | 105 N/m, 2 mm gap | 155 N/m, 3 mm gap | Fixed response |
|---|---|---|---|---|
| Press | Hold 1.00× or 1.35× | Hold 1.35× | No success | Hold 1.35× |
| Release | Return 1.00× or 1.35× | Return 1.00× or 1.35× | Return 1.00× or 1.35× | Return 1.00× |
| Turn | Hold 1.00× or 1.35× | Hold 1.35× | No success | Hold 1.35× |

The same sets recurred in each of the three friction draws per goal and level. These are **post hoc existence controls** on one generated approach. The program still needs the stored trajectory and its servo. The lookup needs no new perception at the midpoint. A more capable controller could find other solutions. “No success” describes the five tested actions, with no implication of mechanical impossibility.

For a finite action library, define $A_e^+$ as the set of commands that succeed in scene $e$. On a fixed scene distribution, compare the best policy with full scene information against the best policy with only the public goal $g$.

$$
V_{\rm scene}=\mathbb E_e[\max_m J(e,m)],\qquad
V_{\rm goal}=\mathbb E_g[\max_m \mathbb E[J(e,m)\mid g]].
$$

Both equal $21/27$ with equal candidate weights. The gap is **zero** even with perfect sensing. This result is stronger than a failed tactile ablation. No additional observation at this decision can raise the ceiling on binary completion. Touch could still reduce peak loads, energy, or the number of demonstrations required to learn the lookup. Those are different endpoints. The [two-pad study](experiments/pinch_seed7.json) found a related shortcut with one constant squeeze. Changing the public goal defeated a single universal action while leaving a policy indexed by goal sufficient.

For the next benchmark, require two scenarios with the **same goal**, different feasible action sets, and a positive gap between the scene and goal ceilings. Then test whether the distinction is available through touch before action divergence. Compare $V_{\rm goal}$, a policy with vision and proprioception, a policy adding touch, and $V_{\rm scene}$ at equal decision deadlines. A positive scene gap alone may identify an unobservable problem. If all policies fail, inspect the action library and contact mechanics before investing in perception.

### Which quantities did the model actually learn?

I re-scored the [archived post-curriculum audit](experiments/hand_seed7.json) with the [same metric implementation](src/tactile_spade/hand/audit.py). Each entry averages six branch scores, with 12 future intervals per branch. **Persist** repeats the last pre-branch simulated observation. **Command** predicts that the hand tracks its accepted reference exactly and all loads vanish. **Retrieve** returns the original training trace with the same goal, timing and motion mode at the nominal fixture setting. It has no access to the audit future. The [control script](experiments/hand_pressure_cost.py) checks command agreement, capture and URDF identity and reproduces the saved forecast metrics.

| Branch-average error or overlap | Command | Persist | Retrieve | Post-loop model |
|---|---:|---:|---:|---:|
| Linear position MAE, mm | 0.222 | 1.195 | **0.011** | 0.383 |
| Angular position MAE, rad | 0.00159 | 0.00101 | **0.00018** | 0.00441 |
| Linear drive effort MAE, N | 0.203 | 0.285 | **0.018** | 0.408 |
| Rotary drive effort MAE, N·m | 0.00803 | 0.00504 | **0.00090** | 0.01541 |
| Pressure grid MAE, Pa | 64.05 | 33.21 | **7.31** | 45.52 |
| Pressure MAE on native taxels above 1 kPa, kPa | 72.11 | 21.61 | **8.25** | 18.50 |
| Contact IoU above 1 kPa, higher is better | 0 | 0.815 | **1.000** | 0.484 |
| Net force component MAE, N | 0.1269 | 0.0851 | **0.0149** | 0.1115 |
| COM moment component MAE, N·m | 0.000178 | 0.000280 | **0.000020** | 0.000925 |

The model improves on persistence for loaded pressure and linear position. It loses to copying the command for both position metrics, and to predicting zero for rotary effort and moment. A small absolute moment error can be large relative to this fixture’s actual signal. The retrieved trace wins every column because the approach, geometry and command timings are nearly repeated. Exact retrieval is intentionally strong here. Its advantage measures the narrowness of this test. It could disappear under unseen contact locations, command sequences or object geometry. Make nearest-neighbor retrieval with a declared pre-action distance a standing baseline and withhold whole contact sequences.

These are single sampled trajectories evaluated with point errors. A calibrated stochastic predictor can incur higher sample MAE than a conditional median. Compare conditional medians for MAE, conditional expectations for squared error, and full samples for event reliability, multivariate energy score, tail coverage and temporal dependence. Never select a sample after seeing the realized trajectory. A model intended to rank actions should also beat a baseline on the sign **and magnitude** of within-scene action effects. Low average error on the common approach can coexist with reversed rankings at the decision.

### Does the designer receive a useful signal?

The [sweep](experiments/hand_design_audit.py) freezes `fit/world.pt` after the 240 initial updates, **before** any curriculum fitting. It asks how well that model screens the actual candidate stream. It uses common noise seed 7 and two integration steps. The previous table uses the **later** `loop/world.pt` with eight steps at another setting. The two tests answer different questions. This is a retrospective diagnostic with correlated scenes, repeated goal mechanics and one learner seed. It does not recreate the changing checkpoint and actor of each round.

For each round, goal and fixed mode, order the three settings by the designer’s [unclipped margin](src/tactile_spade/hand/learning.py#L180). Press and turn use terminal travel minus 4 mm. Release uses the lesser of excess peak travel over 4 mm and remaining clearance inside the 1 mm return band, over the predicted suffix. Convert turn angle to travel using the 40 mm lever. Compute the same statistic from **native command endpoints**. This isolates the forecast input to the score. The production sampler also clips that term, includes visit and progress information, samples different actions when observations differ and reserves exploration.

| Ranker | Smallest native margin selected, out of 45 | Correct pair order, out of 135 | Mean excess margin over the true minimum |
|---|---:|---:|---:|
| Uniform choice, exact expectation | 15 | 67.5 | 1.478 mm |
| Always prefer higher stiffness and gap | 21 | 63 | 1.135 mm |
| Recurrent center head, before flow sampling | 9 | 50 | 2.241 mm |
| Two-step generative sample | 11 | 47 | 2.460 mm |

Excess margin is the native margin of the chosen scene minus the smallest native margin in its triplet. It guards against overinterpreting near ties. This test measures ability to locate a challenging response. The hardest setting can be unresolved, so learning progress still requires a separate test. In particular, “choose stiffest” would repeatedly select the unresolved press and turn level.

Two errors compound.

- **Forecast error.** The sampled travel criterion classified every press and turn branch as passing and every release branch as failing. Its sign matched 45/135 executed verdicts, with 72 false passes and 18 false rejections. The current code uses a continuous priority and does not certify success with that sign. The threshold diagnostic shows what would happen if a future planner trusted it. The modeled margin MAE was 3.44 mm. Of 1,658,880 predicted taxel-intervals, only 1,474 had simulated mean pressure above 1 kPa. Pooled error was 66.12 Pa against 69.96 Pa for zero, but 36.22 kPa on those loaded samples.
- **Objective error.** Even exact native command endpoints produce nine false passes. The [judge](src/tactile_spade/hand/native.py#L203) requires sustained displacement over 32 final substeps, checks resultant force and tests loss of contact for release. The ranking proxy discards that information. A positive terminal margin of about 0.004 mm occurred on a failed high-stiffness press. Additional model capacity cannot repair a mismatch in the statistic.

Train a small head on **actual evaluator events** and their continuous margins. Predict minimum final-interval travel, release contact dwell, peak load and overload duration at the physical time scale. Test calibration on proposals selected by the ranker and a random audit of rejected proposals. Preserve a distinct label for “no success found in the search budget.” The selector needs to estimate a solvable challenge for the current policy, plus the likelihood of subsequent improvement. Neither low success nor high model error alone identifies one.

### Where the compute goes

“Simulation cost” covers three distinct operations. **Dynamics** resolves interactions that change motion. **Sensor synthesis** maps those interactions to what a specific skin reports. **Search** decides which interactions are worth executing. A neural sensor can save synthesis cost while retaining dynamics. A proposal ranker can reduce the number of simulations while leaving cost per simulation unchanged. Replacing dynamics introduces a third, much harder obligation to maintain a valid interactive state under repeated interventions.

I measured the local [ranking paths](experiments/hand_design_seed7.json) and a separate [pressure-only branch](experiments/hand_pressure_seed7.json) on the same press with 105 N/m stiffness, 2 mm gap, friction 0.6 and a 1.00× hold. The prefix and continuation each span 12 commands or 384 steps at 960 Hz. Times are wall milliseconds for batch one. The host used a Ryzen 7 3700X, MuJoCo 3.3.7, an RTX 3090 for the reduced model and two Torch threads. Each path had three warmups and 25 timed calls. CUDA timings include synchronization, preparation and converting predictions back to host arrays. The pressure probe was timed separately. Compilation and prefix costs are excluded from the cached continuations.

| Work performed | Median ms | p90 ms | What the caller gets |
|---|---:|---:|---|
| Existing `prefix` from reset | 98.43 | 100.05 | Compile, execute and aggregate the approach, including the actor observation |
| Existing full 24-command replay with judge and targets | 220.34 | 223.78 | Compile, execute both halves, check telemetry and construct labels, excluding file writes |
| Copy cached MuJoCo state and continue, axis only | **6.95** | 7.11 | Same 12 travel endpoints the designer needs, without dense contact export |
| Copy state, continue, collect points and reconstruct pressure | 48.38 | 49.17 | Mean and peak normal pressure for every taxel, excluding the other ledger checks |
| Prepare model and read recurrent center | **1.62** | 2.06 | An approximate travel trajectory without diffusion sampling |
| Two-step reduced flow | 13.52 | 14.40 | All modeled fields, including the derived graph |
| Eight-step reduced flow | 39.00 | 39.85 | Same output contract with more integration steps |

**The fair comparison is conditional on the decision.** The implementation samples dense futures and uses one scalar trajectory for ranking. A cached native branch gives that trajectory in about half the two-step inference time. Continuing in native physics with sparse pressure extraction is about 3.6 times slower than two-step inference, but also returns a different quality of answer. The pressure path crosses Python on each tick, transforms contact forces and projects active points in batches. Comparing it with the fast axis branch includes loop and telemetry overhead. It does not isolate a contact solver kernel. Comparing 13.52 ms with the entire 220.34 ms would also charge compilation, prefix, verification and label construction to just one side.

The [pressure probe](experiments/hand_pressure_cost.py) groups simultaneous point loads by tick and taxel before computing the peak. It reproduced the native nonzero support for mean and peak on 12 initial trajectories, 28 curriculum trajectories and the timing case. Maximum discrepancies were 0.0381 Pa for means and 0.0148 Pa for peaks. This verifies agreement with one numerical projection. A physical pressure distribution under an elastomer may differ substantially. Both branches use the same point contact law and assumed areas. The result says nothing about the cost or accuracy of finite-element skin, hydroelastic contact, GPU-batched dynamics or pretrained Predict2 inference.

**Remove redundant computation first.** The [current learner](src/tactile_spade/hand/learning.py#L121) computes a prefix, discards the simulator state and re-executes it for every distinct trial. From the saved three rounds, 27 candidate prefixes, 28 complete training executions and 12 development prefix-plus-replay pairs imply $27(384)+28(768)+12(384+768)=45{,}696$ ticks. A full-state fork at each decision removes $40(384)=15{,}360$ repeated ticks, **33.6%** of those integrations. This is an operation count for the learning loop only. It excludes initial collection, standalone audit and restart. Wall time also depends on state copies, label checks and training. Retain warm starts, hidden contact and actuator state, controller buffers, sensor history and random streams. Compare the entire branched trajectory and verdict before substituting this optimization in training. The probe checks axis agreement, not full state equivalence.

**Break-even condition.** Suppose an exhaustive screen would pay $C_s$ per candidate continuation after the same prefix. A learned alternative pays $C_f$ per proposal, reruns fraction $r$ of proposals at native cost, and incurs amortized overhead $A$ per proposal for data generation, model fitting, refresh, calibration and rejected-candidate audits outside $r$. In a common cost unit it wins only if

$$
C_f + A < (1-r)C_s.
$$

For serial wall time on this workload, ignoring $A$, two-step inference cannot beat the cached travel path even at $r=0$. Against the Python pressure path it requires $r<0.721$. At one-third verification it has about 18.7 ms of headroom per candidate before overhead. With eight steps the limit falls to about 19.4% verification. All three comparisons assume equal downstream utility. Misranking can erase any savings. If a uniform learner already executes only the selected third, paying for forecasts on every proposal **adds work** unless selection improves learning. The current branch refit and witness search add further cost. Measure accelerator-seconds, CPU core-seconds, elapsed time and data collection separately when stages overlap.

#### Architecture for reducing tactile cost

| If profiling identifies this bottleneck | First implementation to compare | Condition for keeping it |
|---|---|---|
| Repeated simulation and setup | Cache compiled topologies and fork complete states. Integrate in batches and return event reductions on device | Identical command interventions, state histories, load accounting and verdicts within a declared tolerance |
| Dense skin readout | Store active patch edges with integrated loads. Index taxels per link, scatter only to affected neighborhoods and decode dense fields at observation or audit times | Recover onset, force, moment and peak timing, including uncovered loads and simultaneous contacts |
| Costly elastic sensor response | Fit a local, stateful patch-to-sensor residual against controlled load and unload sequences. Cache geometry, material and pad features | Held-out calibration beats a fitted spatial kernel at equal latency. Test speed, dwell, slip and pad replacement |
| Compliance changes the grasp itself | Use reduced contact mechanics coupled to both bodies, with higher-fidelity comparisons at impact, slip and mode changes | Reaction, dissipation, equilibrium, contact area and trajectory converge over the claimed range. A sensor-only correction cannot change support |
| Too many candidate tasks | Reject invalid programs analytically, retrieve near neighbors, score event probabilities with a compact model, reserve native trials for selections and random audits | More realized target events and retained policy gain per total cost, including missed opportunities |
| Rendering | Generate views from the same timestamped state asynchronously. Cache only permitted visual variants | Better performance on real views at a fixed physical training set, with measured false acceptance and queue cost |

The [current mechanical layout](src/tactile_spade/hand/cosmos.py#L33) uses $3J+31+8N=8{,}289$ of 9,216 available scalars per step for $J=22$ and $N=1{,}024$. That layout allows at most **1,139 taxels** at this joint count. Doubling the taxel count fails the width check. Dense taxel-to-vertex load graphs scale as $O(HNV)$. A hypothetical 12-step, 1,024-taxel, 2,048-vertex FP32 graph costs **96 MiB per sample** for one channel before gradients. The current eight-corner graph costs 384 KiB. Use ragged paired surface anchors and local weights, with dense rasterization on demand. The cost of distributing $K$ active points over up to $b$ neighbors scales with $Kb$ after candidate lookup. Writing an entire dense output still costs at least its size. Track lost load and peak error under truncation.

[TacSL](https://arxiv.org/abs/2408.06506) provides a relevant GPU sensor simulation baseline. Its speed result belongs to its own sensor and simulator comparison. The relevant design lesson is to compare a specialized sensor path before training a whole-scene generator as a substitute. [Short branched model rollouts](https://arxiv.org/abs/1906.08253) motivate a second experiment in which predictions start from measured or simulated states and terminate at a calibrated horizon. A horizon measured on steady contact cannot automatically extend through an impact or grasp transition.

### The model I would train

Retain the [specification's four interfaces](TactEgo_designer_spec.md#2-four-interfaces-and-three-feedback-loops). [Cosmos Policy](https://arxiv.org/abs/2601.16163) supports the idea of adapting a video prior for action, future observation and value generation. [SPADE](https://arxiv.org/abs/2608.19197) motivates adapting executable environments using a privileged-hint comparison. Neither result establishes accurate tactile intervention prediction or a cheaper physical simulator on this hand.

**Define the physical state before choosing a backbone.** Let $h_t$ be the history available by the decision deadline, $z$ the scene program and latent properties, $E$ the versioned hand, $x_t$ the coupled mechanical and contact state, $a_t$ the accepted actuator reference and $s_t$ the sensor's internal state. A useful generative factorization is

$$
(u_t^{\rm req},a_t)\sim \pi_\theta(u_t^{\rm req}\mid h_t,g,E)\,C_E(a_t\mid u_t^{\rm req},h_t),
$$

$$
(x_{t+1},L_t)\sim F_\phi(\cdot\mid x_t,a_t,z,E),\qquad
(s_{t+1},y_{t+1})\sim S_\psi(\cdot\mid s_t,L_t,x_{t+1},E).
$$

$L_t$ is the within-interval contact history and $y$ is the sensor observation. Infer an initial distribution over hidden state and material from history, or supply the actual scene and state to a privileged offline predictor. Clamp accepted commands for intervention tests. For feedback rollout, update the state belief and sample the next action from the resulting observation history. An open-loop completion conditioned on a whole future command chunk is a different query. A controller acting at the next step cannot know an action that will be chosen using a later touch.

1. **Human evidence.** [EgoPressure](https://yiming-zhao.github.io/EgoPressure/) informs pose and pressure supervision. [EgoPHI](https://arxiv.org/abs/2608.13014) adds mesh contact and 3D force hypotheses using image and object geometry, with simulation-derived supervision and instrumented evaluation. The [current adapter](src/tactile_spade/hand/recording.py#L82) consumes registered inputs, reduces dense force to magnitude and pools to markers. Its proximity fallback contains no measured load. Keep camera scale, force scale, hand–object registration and other supports uncertain. Separate inferred, simulated and measured labels with loss masks. Require a raw-video versus mocap-assisted comparison before claiming unconstrained ingestion.
2. **Transfer the task.** Preserve object part and material anchors, phase, plausible load directions, relative importance, desired body motion and admissible wrench ranges about a declared origin. A pair of equal opposite squeezes can increase both pad pressures without changing object motion or net wrench. A support can carry the same weight as a grasp. Normalizing a field discards its amplitude. Human per-vertex values and robot pressures are therefore embodiment-specific. The current IK is a warm start. Use sampled feasible contact modes and dynamic residuals, then replay actual commands without supplying target forces or object motion. Keep valid failures.
3. **Learn a joint contact process.** Encode causal visual history once, using separate tokens for scene geometry, controller state, recent motion, each pad and time gaps. Predict contact appearance, persistence, slip, unloading and release before conditional loads. Sample a common hidden interaction for joint state, drive effort, object response and taxel histories. Resolve forces at paired hand–object anchors. Integrate world-frame forces and moments with explicit uncovered loads, then predict sensor readings with an independently calibrated observation operator. Preserve substep onset, impulse and duration even when returning 30 Hz summaries. Keep an independent wrench head as a disagreement monitor.
4. **Distinguish action, effort and torque.** For a position servo, model tracking error, velocity, saturation and realized generalized drive effort. The three wrist slides have units of N. The rotary drives have units of N·m. Shaft current, gearbox torque, tendon force, passive spring torque and contact load need separate observations or a known transmission model. A torque-controlled policy requires a new action contract. The present six driven wrist axes and disabled self-collision give capabilities that may disappear with a real arm.
5. **Train and test by use.** Start with aligned robot trajectories and matched changes to one accepted command or disturbance. Train a small causal model and a retrieval baseline, then test frozen and adapted video features on the same splits. Use event likelihoods, area-weighted traction errors, state and effort likelihoods, calibrated sensor residuals, impulse balance and separate force/moment errors. Retain the shared generative model as an offline teacher only where its joint samples improve decisions. Distill compact estimates of task margins, failure modes and uncertainty for the designer. Train the actor with fresh proprioceptive and tactile feedback at the actuator interface's real cadence.

**Two implementation details matter for recursive use.** In [`World.prepare`](src/tactile_spade/hand/cosmos.py#L112), the recurrent center and contact classifier receive command, state, scene and visual features. The skin projection enters the flow conditioning separately. In the timing-scene probe, zeroing a pressure input whose maximum was 104.85 kPa changed sampled travel by up to 0.237 mm but changed the contact scores by exactly zero. A thresholded inactive taxel cannot be restored by the flow correction. Fuse measured touch and its validity history before the contact decision. Compare with a missing-touch token and spatial shuffles. A forced zero is an intervention on the network input, with no guarantee of representing a realizable state.

The [flow block](src/tactile_spade/hand/cosmos.py#L149) can see later planned commands. In a common-noise hold/return pair the first six future commands were identical, yet predicted travel differed by up to 0.00193 mm within those six intervals. This small dependency is consistent with a full-chunk predictor. It is insufficient evidence of causal step dynamics. Test invariance of the earlier **distribution** under randomized changes to the later plan, plus long rollouts with repeated observation feedback. A shared-noise path test is stricter than equality in distribution. Keep the present predictor outside the authoritative `step` function.

### From recursive selection to continual capability

The next milestone is a teacher that can **make an observable failure recur, teach a correction and verify retention**. The [proposed task program](TactEgo_designer_spec.md#task-program) is an appropriate compiler boundary. Keep new scene parameters, goal graphs and disturbance schedules editable. Keep physics integration, action limits, access to hidden state and completion predicates under independent control.

| Curriculum expansion | What changes physically | Test that would justify the next expansion |
|---|---|---|
| Supported grip to unsupported hold | Withdraw a known support, vary friction and independently calibrated load tolerance, give the actor a low-load probe | Same public goal, incompatible successful actions across paired scenes, a feasible witness per scene and incremental value from causal sensing |
| Hold to disturbance recovery | Apply signed torque at randomized times, vary contact area independently of load, permit corrective finger motion | Predict onset and first slipping patch. Recover more often conditional on an induced slip while retaining ordinary holds |
| Recovery to articulation and insertion | Add a real joint detent, then alignment, obstruction and lateral load constraints | Verify joint travel, axial depth, force limits and rejection of shortcut motions. Withhold unseen transition orders |
| Compose dexterous tasks | Regrasp, reorient, actuate and release with an executable branch on loss of contact | Retain earlier behaviors on old assets, acquire new compositions on held-out geometry, count structural novelty by realized contact sequence |

Deformables need two-way material dynamics and state history. Occlusion changes information availability and must be tested against physical twins. A fresh texture, new random seed or renamed hinge does not constitute a new capability.

For each generation, freeze the actor, predictor and sampler. Retrieve a failed event and a successful neighboring strategy. Propose typed physical changes and record the probability of selection. Compare uniform selection, stratified difficulty, [prioritized replay](https://arxiv.org/abs/2110.02439), frozen discovered tasks, hint regret and model-guided selection on common proposal support. Keep random audits of low-ranked tasks and a rehearsal allocation. Use the same student, reset, disturbance and random draw on both sides of the hint comparison. An independent witness establishes reachable success in simulation. It does not establish that a blind student can infer the hinted mode.

The hand implementation currently adds a logit bias toward the first successful mode. Compare this with an irrelevant hint and a cue the student can infer from observations. Route model disagreement to data collection, invalid physics to quarantine, unobservable distinctions to sensing redesign and feasible student mistakes to practice. Bind every appearance variant to a physical parent. A changed material or trajectory requires fresh dynamics. Keep prediction-only samples out of the verified corpus. Periodically anchor the distribution to independent measurements so successive generations cannot validate each other's errors.

**Pay the designer for measured learning.** On a subset of proposals, fork one policy and optimizer state. Train on either the proposed batch or a matched reference batch. Measure the difference on fresh development scenarios and subtract forgetting on earlier families. Charge both arms for failed searches, witnesses, probes, data fitting, rendering and verification. Record elapsed time and compute separately. Estimate gain per cost with intervals clustered by source capture, physical instance and learner seed. Only the final untouched test can support a generalization claim.

The [original roadmap](#reassessing-the-roadmap) combines raw throughput, admission and hardware targets. Use the following investment gates before adopting those numbers.

- **Representation gate.** On new commands and contacts, beat copied commands, persistence and retrieval on the quantities needed for the decision. Demonstrate impulse, contact timing and tail-load calibration against independent references. If only the event predictor wins, deploy that predictor for offline selection.
- **Simulation gate.** Compare no forecast, cached dynamics, specialized sensor kernels, a small event surrogate and the full model at matched fidelity. Require lower end-to-end cost per verified useful event and no unacceptable loss of rare-event recall. Recheck after batching. Count an actual 30 Hz control transition separately from its 32 physics steps.
- **Learning gate.** Require measurable headroom for adaptive control, improvement over the strongest fixed curriculum under matched budgets and retention after interference. If a static archive ties, ship the archive. If a policy succeeds without touch, investigate whether the task actually requires it.
- **Scale gate.** Expand the domain only after verifying the next physical mechanism, observation contract and stateful reset. The current single-window trainer, synthetic clip, constrained object and offline controller cannot substantiate the proposed cluster throughput, five-domain mastery or robot success targets.

### Reproduce the new controls

Use the [hand installation and asset requirements](HAND_PIPELINE.md#install-and-reproduce). Run from the repository root. These commands generate a fresh dataset and use the reduced, random-initialization model. The audited local run was `data/hand_smoke/run`. The URDF and model checkpoints are outside version control. The JSON reports include the capture and hand hashes. The scene report also contains the initial checkpoint hash, version information, candidate parameters, individual trial outcomes and latency samples.

```bash
RUN=$(mktemp -d)
echo "$RUN"
tactego-hand demo --urdf assets/urdf/allegro_hand_v4_tactile.urdf \
  --device cuda --steps 240 --rounds 3 --seed 7 --out "$RUN/run"
tactego-hand audit --session "$RUN/run/session" --base tiny \
  --checkpoint "$RUN/run/loop/world.pt" --seed 7 --sampling-steps 8 --out "$RUN/audit"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
  python experiments/hand_design_audit.py "$RUN/run" "$RUN/design.json" --device cuda --repeats 25
python experiments/hand_pressure_cost.py "$RUN/run" "$RUN/pressure.json" --audit "$RUN/audit"
```

For CPU reproduction omit both `--device cuda` flags. The CPU check on the archived weights picked 9/45 minima with the sampler versus 11/45 on CUDA. Shared seed numbers need not produce identical random tensors across devices. Re-training may also change the proposal stream. The script's `feasible` field counts scenes with a witnessed success within the bounded library. For each group of three levels, excess margin is `axis[selected] - min(axis)` in millimetres. For pooled pressure error divide the sum of error totals by the sum of matching counts. The original six-branch comparison instead weights each branch equally.

**Decision to revisit.** A calibrated video-conditioned model that reliably predicts unseen contact transitions, reduces costly high-fidelity queries and teaches retained skills under the same total budget would justify scaling this design. The present evidence supports a smaller next build around state branching, event prediction, explicit sensor calibration and a task that genuinely needs tactile feedback.

---

## Designated-hand implementation and intervention audit

**Decision — keep the trained checkpoint for offline regression. Do not use its forecasts to certify a task, control hardware, or claim tactile skill acquisition.** The [hand pipeline](HAND_PIPELINE.md) now runs from a video file and synchronized motion capture through contact-weighted URDF retargeting, native hand replay, conditional flow training, intervention scoring, policy updates and checkpoint restart. This section supersedes the earlier two-pad scope where noted. The analytical study and original repository audit follow as historical evidence.

The current experiment answers two engineering questions. A 22-coordinate hand can run through the data path while preserving separate references, realized positions, efforts, contact points, estimated taxel pressure and object wrench. Changing the accepted action can change the learned forecast in the right direction. **The forecast still misses most of the magnitude of the intervention.** That matters for a designer selecting tasks near failure thresholds.

### What actually ran

- The [recording adapter](src/tactile_spade/hand/recording.py) read a generated 25-frame FFV1 clip and 97 samples of registered object motion and pad markers. It used an explicit relative-load sidecar. The dense UV and vertex ingestion path was tested on known arrays. No real egocentric recording, mocap sequence, calibrated sensor trace or pretrained EgoPressure or EgoPHI estimator was available for this run.
- The [compiler](src/tactile_spade/hand/native.py) used the local Allegro v4 tactile URDF, digest `6754896fef5a0e40f41dc2ebe9a8a16982645233ab3f2929506a9d742bf8d5fd`. Native MuJoCo integrated 32 substeps per 30 Hz command. The model has 16 finger joints, six driven wrist coordinates and 1,024 taxels. The generated motion is primarily wrist translation driving the index tip. A moving wrist can solve these tasks without finger coordination.
- The training corpus contains three goal labels and four motion branches per label. Press and release share the same slider mechanics. Only the success predicate differs. Turn uses a spring-loaded hinge. These twelve traces contain repeated dynamics and one source demonstration. The held reference passed press and turn and failed release. The return stroke passed release and failed the sustained tasks. This removes the earlier universal constant hold shortcut while leaving a simpler goal-to-motion lookup shortcut.
- The [model](src/tactile_spade/hand/cosmos.py) uses a Diffusers Cosmos transformer. The RTX 3090 run used **1,516,209 trainable parameters initialized from scratch**, 240 flow-training updates, then three curriculum rounds with additional forecast updates. The account received HTTP 403 from the [gated NVIDIA Predict2 repository](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World). I exercised the local checkpoint path with a reduced transformer and Wan VAE serialized in Diffusers format. Gradients reached the attention adapters with frozen base weights. No NVIDIA weights were fine-tuned.
- The actor samples a motion variation after a measured prefix. The privileged designer ranks three candidate physical settings per goal using a forecast of task-axis displacement, signed hint effects, past development changes and a visit bonus. The actor has one learned decision per episode. The hint biases it toward a successful action found by a simulator search. The resulting gap is partly a measure of that extra information. Only the blind action contributes a policy gradient. The simulator and evaluator remain outside the learned model.

### Forecast audit

The [paired audit](src/tactile_spade/hand/audit.py) compares continued hold with a return stroke on a separate parameter setting. Each pair shares the human clip, executed prefix, model checkpoint and noise draw. Each prediction covers the final 12 commands. The lever endpoint is angle times a 40 mm reference arm. Numbers below come from [the saved experiment record](experiments/hand_seed7.json).

| Task | Native endpoint change | Initial prediction | Revised prediction |
|---|---:|---:|---:|
| Press | −5.747 mm | +0.0034 mm | −1.095 mm |
| Release | −5.747 mm | +0.0036 mm | −1.104 mm |
| Turn | −5.586 mm | +0.0002 mm | −1.076 mm |

The first model learned nearly identical endpoints for distinct commands and predicted pressure over empty skin. I changed the representation to servo tracking error about the clamped reference, scaled displacements and command increments, recurrent action conditioning, an explicit contact classifier and a flow residual around a learned conditional mean. The second run also added matched action branches and increased initial training from 48 to 240 steps. These simultaneous changes and repeated evaluation on the same diagnostic scenes preclude causal attribution. The next comparison needs fresh captures and fixed update budgets.

| Revised metric, mean across six dependent branches | Value | Research consequence |
|---|---:|---|
| Absolute pressure error over the whole grid | 45.52 Pa | The all-zero baseline already gets 64.05 Pa. Sparse unloaded cells dominate |
| Absolute pressure error where native reconstructed pressure exceeds 1 kPa | 18.50 kPa | Averages only 10.83 active taxel-time samples per 12,288 per branch. Evidence is concentrated in very few locations |
| Contact intersection over union at 1 kPa | 0.484 | Track onset, area and false contact in addition to load magnitude |
| Prismatic / rotary position MAE | 0.383 mm / 0.00441 rad | Tracking a known reference explains much of this accuracy. Compare with copying the command |
| Prismatic / rotary effort MAE | 0.408 N / 0.0154 N·m | Simulated ideal drives only. The wrist channels are consequential |
| Hand-on-object force / moment component MAE | 0.112 N / 0.000925 N·m | World axes about the box COM, excluding the fixture reaction |
| Forecast vertex-force sum versus force head MAE | 0.098 N | Internal disagreement approaches the error against native force. Do not use either head as a verifier |

The load graph conserves its pressure marginal by construction. This is not an independent closure test. Pressure at a taxel comes from point forces divided by nominal area. Changing grid density or the 3.5 mm assignment radius can alter peak values without changing solver dynamics. Validate a sensor response operator under controlled loading and unloading. Evaluate calibration per pad and measure the fraction of load falling outside supported skin. Only then should the designer be rewarded for eliciting localized pressure or edge slip.

### Learning and retention

On three fixed development scenes the greedy policy passed release alone at initialization and after round one, release and turn after round two, then press and turn after round three. A resumed fourth round passed all three. This is one sequence of deterministic checks on one clip. The temporary loss of release is a retention warning. There is no independent cohort, matched uniform arm, policy-fork effect estimate or latency-constrained feedback controller in this hand experiment. Preserve the earlier five-arm control study separately.

The next discriminating test should compare a goal-only lookup policy, a reference-copy policy, proprioception alone, and progressively richer touch under identical action libraries. Pair fixtures that look the same until probing, randomize wrist authority, and independently vary contact location and load. Score intervention direction **and amplitude** on unseen operator, asset, material and session splits before using model scores for curriculum promotion. A planner should explicitly abstain when its error band straddles a task threshold.

The complete repository suite passed **43 tests in 124.00 seconds** with the optional hand dependencies. I also built the wheel, installed it in a temporary directory and forecast a release from its CLI outside the source tree. The local `data/hand_smoke/` directory retains the generated session, learned checkpoints, paired rollouts and restart. It is excluded from version control. The [runbook](HAND_PIPELINE.md) documents the file formats, training commands and supported URDF subset.

---

## Earlier two-pad study and decision on the revised thesis

**Invest in a physically grounded egocentric model as an adaptive environment designer. Require evidence of incremental policy learning before scaling video adaptation.** The central hypothesis is that predictions of contact under *alternative accepted actions* can identify physically realizable, observable challenges that teach a policy new dexterous capabilities faster than a strong fixed curriculum. A model that accurately predicts that a grasp will fail may select tasks the learner cannot improve on. A designer that elicits failure may teach nothing. Evaluate the causal benefit of training on the selected tasks.

I implemented a first falsifiable experiment under [continual](src/tactile_spade/continual/). **Uniform and model-guided training both went from four to six successful development holds out of six. They executed the same trials. A fixed squeeze passed every additional audit scene.** The controller discovered an action that works over a narrow task family. This is evidence that the loop executes, with no demonstrated gain from the learned designer, tactile reasoning, video pretraining or continual acquisition. Keep the benchmark as an integration regression. Expand its mechanics before expanding its parameter count.

### Is this a new Cosmos model?

For the proposed production learner, **fine-tuning a Cosmos video prior is a plausible initialization experiment**. [Cosmos Policy](https://arxiv.org/abs/2601.16163) adapts Cosmos-Predict2 and generates actions, future images and values in its latent process. TactEgo requires additional predictions with different time bases, frames, uncertainty and physical constraints. The work also includes the robot data engine, independent evaluation, policy optimization and a task selection process. No Cosmos checkpoint was loaded or fine-tuned in this revision.

For one embodiment $E$, let $h_t$ contain only information available by the decision deadline, $g$ the goal, $z$ a training scene and $C$ the controller. Express the system as

$$
U^{req} \sim \pi_\theta(\cdot\mid h_t,g,E),\quad
U^{acc}=C(U^{req},h_t),\quad
Y \sim F_\phi(\cdot\mid h_t,U^{acc},g,E,z).
$$

The designer can condition a privileged predictor on $z$. Online planning needs a posterior over hidden scene variables inferred from observations or a separately trained predictor with the privileged channels absent. Clamping an action token at inference does not identify its intervention effect from observational data. Collect randomized branches with matched pre-action state, controller memory, contact history, random streams and latency. Include rejected references, overloads, recoveries and failures with the actual downstream commands. Keep actor likelihoods attached to what the actor sampled.

A URDF defines ordered joint coordinates and geometry. A drive model is needed to map shaft angle, current, torque, generalized force, measured position and saturation. For a position interface the actor proposes references and the predictor estimates realized effort. A torque interface has a different action vocabulary. In this experiment a 10 mm pinion maps shaft torque to a prismatic joint force. A 0.016 N·m shaft command gives 1.60 N under the ideal transmission. Simulated shaft effort equals commanded torque by construction. Excellent torque prediction here can amount to copying the input. Pressure responds to contact and can differ substantially from requested force divided by nominal area.

### From human imagery to a realizable robot trial

| Stage | Current executable boundary | Next acceptance criterion |
|---|---|---|
| Human evidence | [EgoPressure](https://yiming-zhao.github.io/EgoPressure/) motivates simultaneous pose and UV pressure. [EgoPHI](https://arxiv.org/pdf/2608.13014) motivates geometry-conditioned, two-surface contact and force estimation. Local Stage 1 produces synthetic proxies. The new adapter accepts its right-hand layout | Register the actual estimator meshes, camera clock, handedness, visibility, pressure units and scale. Report conditional error on unseen subjects, tools and contact phases. A planar pressure label cannot identify curved shear |
| Correspondence | [Transfer code](src/tactile_spade/continual/transfer.py) queries nearby object vertices, scores contact using hand and object confidence, relative force, UV pressure and gap, then removes the camera transform. Invalid hands produce zero supervision and index −1 | Replace nearest-vertex selection with persistent part, triangle and barycentric anchors with remeshing uncertainty. Demonstrate invariance under camera motion and intentional changes under relative object motion |
| Kinematic retargeting | A weighted least-squares trajectory uses the existing URDF pad Jacobians, position limits, velocity boxes and temporal regularization. The design is analogous to [dex-retargeting](https://github.com/dexsuite/dex-retargeting). The code does not invoke that library | Compare fingertip-vector, object-anchor and contact-aware warm starts. Add orientation, self-collision, environment distance, wrist support and joint coupling. Test unobserved and contradictory anchors |
| Kineto-static transfer | Only simultaneous two-pad fits within 2 mm can influence which already successful parent trajectory becomes the demonstration. Default pilot runs omit human priors. Frames with no fitted contact cannot manufacture a measured zero | Jointly optimize pose, force and feasible actuation across time. Re-evaluate contacts at the new pose. Replay commands without proposed object motion, contact forces or load substitutions |
| Physical execution | A separate [native fixture](src/tactile_spade/continual/fixture.py) uses MuJoCo 3.3.7, free-body dynamics, an explicit support, gravity, friction and a timed disturbance. An [external scoring function](src/tactile_spade/continual/evaluation.py) makes decisions from trajectories | Validate a complete driven hand and sensor model with synchronized fixture traces. Match contact onset, pressure distribution, pose, impulse and load response under interventions |
| Visual bridge | A 12 × 12 orthographic fixture camera is rendered from the same state used to build the trace. Auxiliary RGB predictions are supervised on that trial | Calibrate first-person camera pose and exposure. Render exact states in Isaac Sim or an equivalent renderer. Attach generative variants by physical parent and exposure. Check contact visibility, hand identity and depth alignment before use. Keep the physical split fixed across derivatives |

The estimator outputs already share evidence. Stage 1 fuses UV and geometric priors before the new adapter sees them. Reusing these fields in a ranking score is a heuristic and cannot be interpreted as independent likelihood multiplication. The adapter requires a registered rigid object and compatible vertex layout. On a synthetic 36-frame clip I exercised both the packaged fixture and local Allegro path with illustrative, uncalibrated placements. They produced 36 × 2 and 36 × 22 references, respectively. Worst location errors among nonzero-weight contacts were about **67 mm and 39 mm**. The latter 22 coordinates include six virtual wrist axes. This check establishes array and Jacobian compatibility only. Neither placement justifies promoting the result to force supervision. The packaged fixture is an explicit engineering choice grounded in the supplied two-pad example. It is a different embodiment from the local Allegro.

For the hand-scale solver, treat an object contact as a prior over reachable regions and intensity ranks. [Ego2X](https://arxiv.org/abs/2611.24138) motivates the object-centric representation, [ImPress](https://arxiv.org/abs/2612.22931) motivates pressure-guided search, and [ReForce](https://arxiv.org/abs/2608.15560) motivates a force-aware residual around a geometric reference. The next optimization should minimize robust anchor, body-motion, relative loading and command-smoothness errors subject to joint limits, drive dynamics, nonpenetration, contact complementarity, friction and Newton–Euler balance. Under hand-on-object forces $f$, hand reaction is $-J^T f$. Solve required actuator effort with that sign and the actual drive map. Count support, articulation, fixtures and external couples exactly once. A weight on a desired human pressure cannot authorize a physically inconsistent robot force. Compare a pressure-guided sampling controller against geometry alone and a shuffled prior with identical rollout budgets.

### What the new ledger and model can actually predict

The [fixture URDF](src/tactile_spade/continual/pinch.urdf) specifies two opposed slides, pad geometry and four vertex samples per pad. The compiler supplies mass, damping, the transmission and collision shapes. The object combines half its mass in a uniform box with half in a point ballast at twice the requested offset. The resulting inertia about its center of mass includes the parallel-axis contribution. The reset starts with 0.5 mm clearance per side and a support beneath the object. After a gentle approach the actor chooses one of six symmetric torque chunks. Withdrawal occurs at tick 56–72 of a 192-tick episode. An external couple, when present, begins at withdrawal. No forecast field enters the equations of motion.

| NPZ quantity | Shape and interpretation |
|---|---|
| `accepted_nm`, `state`, `time_s` | 6 × 2 torque references at 30 Hz and 193 state boundaries at 960 Hz. State order is two slide positions, block xyz, quaternion wxyz, slide speeds, block-origin linear velocity and body-local angular velocity |
| `shaft_nm`, `effort_n` | 192 × 2 ideal actuator outputs and generalized efforts. All accepted inputs are in bounds. Unsupported commands raise an error |
| `edges` | One row per loaded contact with tick, partner, world point, partner-local and block-local coordinates, world force on the block, signed gap and normal force. Partners 0 and 1 are pads, 3 is support. This preserves the point evidence before smoothing |
| `vertex_force_n`, `pressure_pa`, `contact_graph_n` | 192 × 16 × 3, 192 × 8 and 192 × 8 × 8. First eight vertices represent pad loads in hand-on-object sign, last eight the same hand loads on block corners. Summing both double-counts force. Bilinear pad and trilinear block weights distribute each point. The graph uses the outer product of both sets of weights times normal force |
| `hand_wrench`, `support_wrench` | 192 × 6 per source, world axes at the instantaneous object COM. Forces in N and moments in N·m. Gravity and the commanded couple are reconstructed independently. The companion's analytic moment instead uses the pad midpoint |
| `rgb`, scene identity | Seven images, one per control boundary. The record stores XML, hash of URDF and scenario ID. The archive binds scenario, reset, role, accepted command, actor draw, policy probability where sampled and verdict |

[MuJoCo contact forces](https://mujoco.readthedocs.io/en/3.3.7/programming/simulation.html) are expressed in the contact frame. Here the solver uses elliptic friction and three contact components. Rotate each local force with the row-stored basis, account for geom ordering, accumulate lever-arm moments and keep support separate. The evaluator checks active anchors, field reconstruction, drive limits, support removal and translational and angular balance. It accounts for the offset between the free-joint origin and COM, including rotational acceleration and centripetal terms. These checks catch serialization, frame and load-accounting mistakes. Both sides still share MuJoCo and the assumed inertia. Solver consistency cannot establish material fidelity.

For a loaded point $k$, shape weights $a_{ki}$ and $b_{kj}$ on opposing surfaces yield $G_{ij}=\sum_k a_{ki}b_{kj}N_k$. Then $\sum_j G_{ij}=A_i p_i$. The learned correspondence decoder enforces this marginal using a softmax conditional on each source vertex. The graph is a **coarse load interpolation**. Interpolation can assign weight to a distant corner without a point contact there. The raw points carry local geometry. The learned graph lacks exact mesh patch lineage, stick–slip history, split and merge semantics. Predicted vector forces and the learned wrench remain separate estimates and can violate closure. The test for rollout balance does not constrain forecasts.

The [temporal baseline](src/tactile_spade/continual/models.py) has a categorical actor and a separate privileged GRU predictor. The actor receives only the approach history, two rendered frames, touch, proprioception and past torque. The predictor also sees scene parameters and withdrawal timing. It forecasts 160 within-chunk steps from five specified future commands, with normalized diagonal Gaussian heads for mechanical quantities, vertex occupancy logits, a correspondence distribution, five RGB predictions and a success probability. The test changes only the last future command and checks earlier predictions remain unchanged. Separate rollout branches test physical consequences. A diagonal sample does not preserve full joint correlations. The predictor needs a causal latent contact process, rotation-aware likelihoods, transition labels and missingness masks before it can model real asynchronous streams.

[DexTacWAM](https://arxiv.org/abs/2609.24976) motivates preserving fingertip spatial structure, [Contact-WAM](https://arxiv.org/abs/2612.01086) motivates tactile capacity within joint prediction, and [FAWAM](https://arxiv.org/abs/2606.08555) motivates predicting loads and using recent forces for correction. For the Cosmos study, freeze a documented checkpoint and its tokenizer first. Compare the small baseline, frozen visual features and adapted video weights on the same physical splits. Add per-pad spatial tokens with local pose, graph edges on versioned meshes and high-rate load tokens between video frames. Train an action mask with successful demonstrations, a clamped-command mask on valid successes and failures, and a privileged scene mask for offline design. Audit causal visibility separately for every mask. Quantify contact timing, pressure extrema, slip, impulse, wrench about a declared origin, outcome calibration and latency. Require a gain in deployment utility per measured cost before retaining video adaptation.

### The three updates and their counterfactuals

The [analytical inverse](contact_task_designer.py) generates four mutations with two signed variants each for eccentric ballast and externally applied moment. Three requested minimum capacity fractions, 0.76, 0.85 and 0.94, give 18 candidate programs. The solver screens mass, COM, coefficient of friction, moment and ideal hold feasibility. It cannot prove that a hand can execute the task. A fixed 1.60 N witness and 0.90 N negative control are tested before any candidate gives actor credit. A failed witness or a passing negative control makes the candidate unresolved. Ledger violations abort and enter quarantine. The design program has no access to the evaluator, time integration or controller limits.

- **Actor.** Imitate an independently successful parent command, then apply one on-policy, baseline-subtracted policy gradient per round on sampled blind trials. The stronger-squeeze cue adds a fixed logit bias. Hinted and blind runs share frozen weights, withdrawal tick and inverse-CDF sampling draw. Log both probabilities and signed outcomes. This tests a narrow behavioral cue. The cue does not reveal a hidden material ID or use a privileged feasibility controller. There is no online reflex after choosing the chunk.
- **Forecast.** Fit all eligible native training executions including failed holds, controls and interventions. Preserve execution identity so the same scene, reset and action used in different roles produce one training trace. A development trajectory can affect the sampling distribution through an aggregate score. It never enters the forecast loss. Only pre-decision observations and accepted future actions are used as time-varying inputs. Freeze weights during proposal scoring.
- **Designer.** A finite proposal distribution uses expected failure under the current policy, past family-level development gain, signed hint gap and a count bonus. A 20% uniform mixture buys random audits. A second actor starts with identical parameters and trains on matched parent draws. Estimate gain by the paired difference after training those two copies on their respective batches. The regret arm adapts [SPADE's difficulty and hint objective](https://arxiv.org/pdf/2608.19197) to a unit-scale binary gap with a nonnegative floor and a 40–60% success plateau. This implementation uses a bandit rule. It does not reproduce SPADE's shared language model, optimizer or training scale.

The archive separates prediction errors, student failures, rehearsal, unresolved controls and invalid traces. In this implementation those are **diagnostic tags**. All eligible blind samples receive the same policy-gradient treatment. A high prediction error triggers no separate sensor calibration job. There is no test yet for indistinguishable hidden states, forced rehearsal allocation, event-specific acquisition model, explicit learned cost penalty or structural subgoal synthesis. These distinctions matter because predicting an easy-to-exploit failure is a much weaker result than teaching recovery.

### Pilot results and what failed

I ran the [five-arm CPU experiment](experiments/pinch_seed7.json) with seed 7, three rounds and two matched trial pairs per selected program. Each arm consumed **23,040 physics steps**, including proposal prefixes, controls, matched learner forks, six development scenes per evaluation and the end audit. Each ran the same forecast training schedule even when selection ignored it. This is an interaction-matched smoke test. Host time varied with contention and the number of distinct training traces. It is too small for a method ranking.

| Sampling arm | Development holds out of six, initial → rounds 1, 2, 3 | Distinct training trajectories | Audit pressure MAE, kPa | Error in pressure change, kPa | Outcome Brier score |
|---|---|---:|---:|---:|---:|
| Uniform | 4 → 4 → 6 → 6 | 42 | 4.033 | 0.826 | 0.142 |
| Stratified difficulty | 4 → 4 → 4 → 4 | 45 | 4.201 | 1.369 | 0.219 |
| Frozen initial six predicted hardest | 4 → 4 → 6 → 6 | 42 | 4.174 | 0.261 | 0.146 |
| Hint regret and difficulty | 4 → 4 → 6 → 6 | 42 | 4.060 | 0.269 | 0.150 |
| Model-guided | 4 → 4 → 6 → 6 | 42 | 4.033 | 0.826 | 0.142 |

**No measured incremental learning.** Uniform and guided proposals selected the same three program indices, 12, 1 and 8. Guided probabilities for those draws were 5.63%, 5.14% and 5.74% against 5.56% under uniform selection. I checked that the entire ordered list of rollout IDs matched. In the guided arm the cue helped one trial in round one and harmed one in round two. Signed gaps were +0.5, −0.5 and 0. Every arm's measured development gain over its corresponding parent-trained fork was zero in every round. The apparent improvement coincided with moving the greedy command from 1.25 N to 1.60 N for *every* development scene. A robust constant policy solves this family. None of these numbers establish a new tactile capability.

**Action-effect accuracy.** The post-training audit uses six additional physically parameterized scenes at 90% ideal capacity, each run twice from identical approach states with 1.25 N and 1.60 N per slide. All withdraw support at tick 57 in this draw. Pressure MAE averages over eight vertex samples and all 160 forecast ticks, with both actions equally weighted. The change metric compares between-command differences in the final 32-tick mean pressure. Brier averages squared event probability error over 12 trials. These twelve dependent trials neither calibrate a confidence interval nor constitute a protected final test.

| 90% mutation | Realized outcome at 1.25 N | Realized outcome at 1.60 N | Measured change, kPa | Guided forecast, kPa |
|---|---|---|---:|---:|
| 154.13 g | Lost pose, 16.89 mm drop | Held | 3.027 | 5.495 |
| Friction 0.3893 | Lost pose, 16.92 mm drop | Held | 2.425 | 3.046 |
| COM +8.53 mm | Held | Held | 2.917 | 2.944 |
| COM −8.53 mm | Held | Held | 2.917 | 3.856 |
| External −0.010044 N·m | Held | Held | 2.917 | 3.798 |
| External +0.010044 N·m | Mean overload | Held | 2.917 | 2.937 |

The guided predictor got the sign of all six pressure changes right. A monotonic squeeze heuristic also gets all six. Its mean absolute force and moment component errors were **0.176 N and 0.00173 N·m**. It assigned 0.646 probability of success to a low-friction drop and 0.645 to the overload. For the heavy block it overestimated the pressure change by 2.47 kPa. The final-tick mean after a drop can include impacts as the block leaves the pads. Separate loss of contact, reimpact and steady hold in the next audit. Compare with an analytic baseline and a constant prior fitted on training only.

**Why the analytical minimum disagrees with native simulation.** The ideal example requires 1.512 N on each pad. At 1.25 N the centered mass and friction variants fail, yet both eccentric variants hold. The finite patch permits centers of pressure to move and create a moment through the normal forces. Contact compliance, finite duration, solver regularization and angular tolerance also affect the result. Isolate these causes by reducing patch height, logging normal and tangential moment contributions separately, extending dwell and sweeping compliance. In the most extreme successful 1.60 N audit hold, the maximum mean on a pad was 13.56 kPa and the highest reconstructed vertex value was **54.24 kPa**. A 14 kPa limit on pad mean permits that event. A peak-sensitive task needs calibrated area and spatial resolution before any safety inference.

**Timestep and event sensitivity.** I also ran [36 fixed-timing replays](experiments/pinch_sensitivity.json) at 960, 1,920 and 3,840 Hz with support removed at exactly 1/15 s. Each command–scene pair retained its binary outcome across these rates. At 1.25 N on the low-friction object, peak pad mean fell from 42.02 to 35.82 to 31.23 kPa. A converged binary task score can conceal an unconverged pressure label. The positive external couple passed at nominal withdrawal but failed the mean limit with tick-57 withdrawal. Keep these as regressions for solver and timing sensitivity. The presence of a Newton optimization algorithm inside MuJoCo confers no independence from that simulator and has no connection to a separate Newton Physics run here.

### Next investment and stop conditions

1. **Eliminate the one-command solution with observable physics.** Construct paired fragile and slippery objects with demonstrably different acceptable action sets, then provide a short, low-load probing interval whose measured response can discriminate them. Establish a witness for each task, a constant-action upper bound and a blind robust policy baseline. If observations cannot distinguish the cases before the deadline and the acceptable actions do not intersect, route the case to sensing or redesign. A privileged hint gap on such a pair would reward hidden information.
2. **Add structural changes.** Graduate from supported hold to lift–hold–place with measured loss of support, signed detent rotation with independent fixture reactions and occluded insertion with depth and lateral loading. These require additional actuators and validated collision geometry. Add rolling contact, slip recovery and tool–target edges before deformables and two-hand internal loads. Index the archive by *realized* transition, signed load, dwell, uncertainty, material, parent and observation profile. A visualization count is a poor coverage statistic.
3. **Establish the metrology boundary.** Characterize drive delay and current-to-effort mapping. Measure normal and tangential loading, unloading, hysteresis, saturation and contact-area uncertainty. Use known off-axis loads and tracked COM motion. Audit attachment and clock alignment. Adopt the [specification's separate simulator roles](TactEgo_designer_spec.md#5-simulator-integration-without-counting-the-same-engine-twice) only after independent regression tests. Record the solver and contact formulation beneath each API. An Isaac visual replay of the same trajectory adds no physics replication.
4. **Scale the validated loop.** Batch scene compilation by fixed topology and cache immutable assets. Carry per-slot reset IDs and separate control, contact, camera and arrival clocks. Run actor updates on vectorized native executions with a bounded prefix controller, alternate slower forecast updates with frozen proposal windows and keep visual rendering asynchronous. Replace the in-memory trace buffer and single-writer archive with immutable sharded trajectories, idempotent joins, signed manifests and bounded replay. The current snapshots store weights and RNG state. Exact process restart also needs the sampling memory, buffer membership, queues and checkpoint lineage.
5. **Make continual capability the endpoint.** Predeclare sustained success, adverse-event bounds and post-interference retention by family. Report the number of newly mastered and retained families per simulator hour, accelerator-hour and measured robot hour, with distinct denominators. Plot held-out performance versus cost, calibration and worst-family forgetting. Compare identical proposal support, frozen discoveries, analytical ranking, independent random audits and the five curriculum arms. Split physical instances, sessions and source clips before variants. Pair scenarios across learner seeds and cluster intervals by object and session. If the frozen archive matches adaptive design at comparable total cost, ship the archive for that regime. If touch or video adaptation adds no gain, keep the simpler controller.

### Reproduction and engineering disposition

The [README](README.md#run-the-contact-experiment) gives installation and run commands. For the resolution study use `python experiments/pinch_sensitivity.py /tmp/pinch-resolution.json` after installation. The final full suite passed **36 tests in 108.77 seconds** on Python 3.12.11 with native MuJoCo enabled. The standalone analytical prototype passed **nine additional tests**. The suite includes a complete single-round experiment, prefix causality, anchor registration, missing-hand handling, tampered traces, unsupported release, drive checks and contact graph marginals. I ran the full suite outside the restricted sandbox because of the Zarr asynchronous I/O issue documented below. The pilot used temporary MuJoCo dependencies. No project environment dependency installation, hosted inference, model download, hardware actuation or independent measurement was required. The wheel now builds with the README and packages both the inverse-design module and fixture. I installed the wheel into a temporary directory and executed a native hold outside the source tree. The legacy local Allegro assets remain a separate reproducibility dependency.

The [v2 command filter](src/tactile_spade/v2/safety_and_real2sim.py) now checks OSQP status, finite inputs, output bounds and post-conversion constraint residuals. Inconsistent bounds and infeasibility abort with no command. I removed the controller handoff from [the integration example](INTEGRATION_GUIDE.md) and added [a regression](tests/test_filter_rejection.py). The old half-metre assisted-lift failure remains in the legacy pipeline. Its artifacts do not enter this experiment. **Keep hardware deployment and promotion of simulated labels to measured ground truth on hold.**

<a id="baseline"></a>

## Original repository audit at db73646

The following audit documents the original code, tests, line numbers and findings before the refactor. Its statements about the wheel, native runtime availability, example controller handoff and infeasible filter output refer to that baseline. The preceding sections report the current disposition. Run historical fault probes only against the original revision in isolation.

**Office of the VP of Robotics Research · 18 December 2026 · Revision `db73646637e8a96aa8cdb1ab8153cd2f9681d509`**

**Decision — fund a bounded validation program. Hold corpus scale-up, claims of physical verification, and hardware deployment.** The team has built a useful executable research prototype. Its strongest work is the separation of human priors, robot trajectories and visual derivatives, the implementation of kinematics and contact primitives, and a trainable curriculum with a fast surrogate. The main scientific risk is circular validation. In several places the mechanism proposing an answer also supplies the evidence used to accept it.

A decisive example comes from replay. I moved the commanded hand half a metre away from the cup while leaving the proposed contacts unchanged. The closest taxel in the logged trajectory was **483 mm away**. The compliant model produced **0 Pa** at every substep. The verifier still accepted the lift, reported **100% contact duration**, and returned a **2.31 kPa** peak. Scaling this workflow today would multiply mislabeled examples.

> **Immediate hardware hold.** In an offline test, the command filter returned approximately **2.143 × 10⁹ on all four channels** for a zero input with conflicting constraints and a declared range of ±1. OSQP reported primal infeasibility. The example in [the integration guide, section 7.2](INTEGRATION_GUIDE.md) forwards the result directly. Disable that handoff until the failure path and independent command limits have been validated. No hardware was commanded during this review.

[Evidence and controls](#evidence) · [Contact mechanics](#mechanics) · [Generative model](#model) · [Safety and v2](#safety) · [Benchmark audit](#evaluation) · [Research priorities](#priorities) · [Reproduction](#probes)

## 1. What would constitute a defensible thesis?

The strongest research question is whether **object-relative contact events and uncertain load distributions extracted from human video improve the safety and sample efficiency of robot manipulation across embodiments**, and whether an adaptive designer can preferentially find *learnable* failures. The decisive comparison is against the same learner, assets, observation quality, supervision and compute with a fixed training distribution. A second comparison must isolate whether joint generation of future sensor and action trajectories adds value beyond an action model with auxiliary heads.

I interpret the requested retargeting target as **URDF**, the format used throughout this repository. I treat the README and local design specification as design intent, the checked-in dashboards as historical reports, and executable paths and interventions as evidence. The scope includes both CLI generations, 51 Python source files, eight test files, the two configuration manifests, local robot assets, packaging, documentation, stored episodes, scene exports and evaluation code. Paths below are relative to [`src/tactile_spade/`](src/tactile_spade/) unless qualified. Line numbers refer to the reviewed revision. The local `junkyard/spec.md` and URDFs are outside version control.

### Research assessment by capability

| Capability | Demonstrated proficiency | Limitation on the claim | Decision |
|---|---|---|---|
| Egocentric ingestion | Clip slicing, quality heuristics, VIO input, synthetic geometry, smooth relative fields | Default clips contain no visual hand motion. Estimated poses are scripted | Validate on instrumented real sequences |
| Embodiment transfer | URDF parsing, forward kinematics, analytical derivatives, region mapping, constrained force allocation | Geometry and forces can separate. Joint efforts are clipped after the solve | Preserve the math kernels, redesign the optimization and verifier |
| Pressure, shear and wrench | Area-weighted traction integration and Newton–Euler targets exist | Incompatible pressure sources, unsupported shear and unbalanced moments can become labels | Quarantine current labels as synthetic diagnostics |
| Generative visual bridge | Control arrays, deterministic restyling, queueing and an audit harness | No live generative inference in the training path. RGB is paired independently of its target | Repair identity and timing before model integration |
| Tactile self-play | Candidate sampling, group-relative optimization, memory, teacher labeling and replay | A low-dimensional simulator shortcut can solve tasks at a distance. Comparison confounds curriculum and coverage | Retain as an algorithmic baseline |
| Generative egocentric model | Conditional action flow, auxiliary heads, a separate chunked policy prototype | No jointly trained future video, torque, dense contact and wrench process | A new research deliverable |
| Whole-body and multi-engine v2 | Typed scene descriptions, exporters, diagnostic solvers and planning interfaces | Shared analytical assumptions drive the comparisons. Symbolic effects substitute for execution | Keep experimental and separate from evidence of transfer |
| Infrastructure | Usable in an existing local environment, real serialization and numerical tests | Broken clean build, missing robot resources, broken joins and incomplete runtime provenance | Fix before recruiting more data or compute |

### The actual information flow

```text
Synthetic stream + metadata → procedural hand and object → relative tactile fields
    → right-hand magnitude → pad means → one-step QPs → assisted replay
    → robot episode → pressure peak, shear ratio, friction → designer context
                    ↘ visual derivative → shared RGB pool ───────────────┐
Designer + memory → template parameters → separate surrogate rollouts   │
    → mixed teacher/student transitions → sampled training targets      │
    → student loss ← independently sampled RGB frames ──────────────────┘
    → student performance → designer reward and next iteration

v2 scene generation → exports, proxy rollouts, symbolic plan checks
                    → separate random-tensor training demonstration
```

There is a real feedback loop from learner performance to task proposals. The end-to-end scientific dependency is much weaker. A specific human contact event does not survive as a corresponding training target paired with its robot view. The v2 demo does not train on v1 artifacts. This distinction determines what a decrease in training loss can mean.

<a id="evidence"></a>

## 2. Independent checks and evidence quality

I ran the repository suite and additional offline interventions. The first sandboxed suite stalled at Zarr asynchronous I/O. A rerun outside that sandbox using the existing environment completed with **29 passed in 112.02 s** on Python 3.12.11. An isolated wheel build from tracked source failed. The intervention script at the end explicitly uses CPU. I did not independently benchmark the claimed RTX 3090 result, use a cluster, call hosted models, run native simulator comparisons or collect physical measurements.

| Intervention or observation | Result at this revision | Interpretation |
|---|---|---|
| Count distinct RGB frames in each 36-frame CLI input, using the four category settings | **1 per stream**. All four passed Stage 1 | The pipeline can report lift and contact on a static picture |
| Instrument raw pressure just before replay substitution | **141 of 144** selected control frames fell below the 5 Pa substitution threshold | 97.9% of these labels enter the fallback branch. The estimate covers only these four fixtures |
| Displace Stage 2 wrist x by −0.50 m, retain proposed forces and object references | Same 10.29 mm position and 3.49° rotation errors as nominal, zero penetration, full contact | A deliberately inconsistent proposal survives the purported independent gate |
| Zero `hand_force_mag_rel` for the cup and retarget | Maximum absolute change in logged `q` was 8.94 × 10⁻⁸ in native coordinates. Peak absolute pressure difference was 1,577 Pa | This fixture changes load allocation while leaving motion essentially fixed |
| Displace the Stage 4 hand by −0.50 m, refresh previous taxel positions, apply one lift/flex step then two zero actions | **32/32** fragile-pinch instances succeeded by step three. Minimum final gap 523 mm, 128 active slots | Stage 4 independently creates load-bearing contact without geometric support |
| Feed the audit only a two-tone foreground silhouette, all internal object/hand distinctions removed | IoU 1.0, motion 1.0, “reason” 0.9999996, accepted | These checks cannot establish contact identity or physical realism |
| Run observability on 32 fragile-pinch instances, seed 42 | Pass with mass R² −3.078, friction 0.203, stiffness 0.966, mean −0.636 | A single easy parameter can carry the gate |
| Join visual source IDs to each run's robot manifest | **18/22** unresolved in `demo_run` and **57/70** in `roadmap_verification` | The persisted store cannot reconstruct most visual training pairs |
| Compare Allegro pad Jacobians to central differences at the joint-range midpoint, step 10⁻⁶ | Maximum absolute discrepancy 1.87 × 10⁻¹¹. NumPy and Torch taxel positions agreed within 7.20 × 10⁻⁹ m | Strong local evidence for the kinematic implementation at this pose |
| Exercise the command shield at incompatible RCM and balance bounds | OSQP 1.1.3 reported `primal infeasible`, output exceeded its box by nine orders of magnitude | A solver return vector is currently mistaken for a feasible command |

### Pressure provenance, fixture by fixture

For each fresh episode I recorded all four substeps per control frame and counted substitutions on the **last substep** of the admitted hypothesis. Separately, I reloaded the four checked-in robot episodes in [the roadmap store](data/roadmap_verification/store/) and evaluated their recorded taxel positions against the corresponding regenerated primitive SDF at each logged object pose. This second test is an endpoint consistency check. Contact can change within a substep, so it cannot identify substitutions on its own.

| Input category | Actual fresh geometry | Fresh substitutions / 36 | Raw peak over substeps (Pa) | Returned peak (Pa) | Stored frames with any taxel at or inside surface / 36 |
|---|---|---:|---:|---:|---:|
| Paper cup | Capped cylinder called `thin_cup` | 35 | 32.75 | 2,305.9 | 8 |
| Bottle cap | Novel rigid cylinder | 35 | 16.49 | 1,878.5 | 5 |
| Rotary knob | Cylinder with scripted joint state | 36 | 0.00 | 3,777.0 | 0 |
| Box | Novel rigid cylinder | 35 | 16.49 | 1,878.5 | 5 |

All four stored episodes have pressure above 1 Pa on all 36 frames. The knob's closest recorded taxel was about 3.95 mm outside. Its fresh replay already shows the failure without any adversarial displacement. These figures refer to the implementation's own contact model. They say nothing about the actual pressures of a physical hand.

<a id="mechanics"></a>

## 3. The central physics question

### What can transfer between hands?

Contact *location on an object*, motion phase, a desired object wrench about a declared point, and admissible load or slip ranges can guide multiple hands. Individual human vertex IDs, normal pressure, internal squeeze and joint torques depend on embodiment. A ring finger replacing a pinky changes moment arms, local compliance and the frictional load budget. Copying normalized values across a hand atlas cannot guarantee the same wrench.

Use the following definitions for forces **on the object**, in one common frame, with reference point $o$, patch area $A_i$, inward normal $n_i$, pressure $p_i$, and shear traction $s_i$.

$$
 f_i=A_i(p_i n_i+s_i),\qquad
 w_o=\begin{bmatrix}\sum_i f_i\\ \sum_i (x_i-o)\times f_i+\sum_i m_i^{patch}\end{bmatrix},
 \qquad p_i\ge0,\quad s_i^\top n_i=0,\quad \|s_i\|\le \mu_i p_i .
$$

A resolved surface-traction integral already includes its distributed moment. Use an additional patch couple only for a reduced model that omits it. Moving the reference point to $o'$ adds $(o-o')\times F$ to the moment. Rotate force and moment together when changing basis. Wrench agreement requires identical sign, frame, reference point, time interval and external-load conventions.

For a free rigid object with known center of mass, inertia and gravity, the total required non-gravitational wrench at the center of mass is

$$
 w_{\rm req}=\begin{bmatrix}m(a-g)\\I_W\dot\omega+\omega\times I_W\omega\end{bmatrix}.
 \qquad G f_{\rm hand}= w_{\rm req}-w_{\rm support}-w_{\rm other}.
$$

[`stage2/inverse_dynamics.py`](src/tactile_spade/stage2/inverse_dynamics.py#L67) is a reasonable implementation of the first expression for its primitive hypotheses. The second equation exposes the identification problem. A table reaction, second hand, joint constraint or external tool can supply the same load. For a static pinch, equal opposing forces can increase squeeze while leaving net wrench unchanged. With $K$ unconstrained point contacts the grasp matrix has at most rank six in $3K$ force coordinates. Friction bounds restrict that family without generally selecting a unique member. A stationary object can carry almost no hand load on a table or require its full weight in free space.

Consequently, monocular video supports a **distribution of feasible hypotheses**. Metric scale, support phase, center of mass, mass, inertia, friction and deformation need evidence or explicit priors. Differentiation also amplifies pose errors. As a scale illustration, a 1 mm position error divided by a 30 Hz timestep squared is 0.9 m/s² before accounting for the differentiation stencil. Propagate pose covariance through smoothing and dynamics, estimate gravity in the calibrated frame, and retain several plausible solutions. Report posterior coverage, sensitivity to priors and an abstention rate. A coefficient expressed in SI units makes a prediction dimensional. Independent calibration establishes its accuracy.

### What the proposed invariant should contain

Retain two separate surface representations. Use a persistent, versioned object mesh with part IDs, triangle IDs, barycentric coordinates, area weights, tangent frames and uncertainty as the transfer reference. Pair it with each embodiment's own surface and sensor layout. Represent a contact as an edge between the two surfaces with a time interval, probability, normal load, shear, slip state and confidence. Track split, merge, slide, roll and release events. For articulated objects, attach points to moving links. For deformables retain material coordinates and deformation state. For unknown back surfaces mark unknown coverage explicitly.

This makes per-vertex fields, topology, pressure observations and wrench mutually testable. A collection of points gives spatial samples. Mesh adjacency and temporally matched contact edges supply topology. A taxel reading is a calibrated observation of the patch through a sensor response. Keep commanded effort, estimated motor effort, contact wrench and measured wrist wrench as distinct quantities.

## 4. Stage 1 | From video to uncertain contact

### Ingestion and camera geometry

- [`cli.py:72–96`](src/tactile_spade/cli.py#L72) creates 36-frame, 160 × 120 fixtures. [`stage1/pipeline.py:31–103`](src/tactile_spade/stage1/pipeline.py#L31) changes depth along the optical axis with fixed rectangle size and zero transverse offset. The background is fixed per clip. Hand boxes, contact scores, occlusion and camera pose arrive as side information. No hand is rendered. A 1.2 s fixture passes because `hoi_miner.py:180–188` reduces the two-second minimum to the available stream length.
- `RawVideoStream` accepts external arrays and VIO, a sensible boundary for real capture. Without supplied scores, [`hoi_miner.py:76–144`](src/tactile_spade/stage1/hoi_miner.py#L76) uses box overlap or central-image intensity variation. Masks use rectangles or saturation, and unknown occlusion defaults to 0.15. The odometry fallback initializes a fixed pose and integrates scaled mean image differences across neighboring pixels. The spatial differences telescope to boundary terms. Interior motion can cancel entirely. This cannot establish metric odometry.
- `fusion.py:219–235` preserves input fps. It does not resample arbitrary sources to 30 Hz. `sqp_retargeting.py:402` uses `cam_T_world @ object_T_cam` as world-from-object. This works if the first matrix maps camera coordinates into world and the second maps object into camera. The names invite the opposite reading. Specify `T_world_from_camera` and `T_camera_from_object`, units, handedness, optical axes, exposure times and gravity. Test with a moving camera observing a fixed object and a known noncommuting rotation and translation.

**Required experiment.** Ingest continuous recordings with timestamps, subject and session IDs, calibrated intrinsics, distortion and VIO. Include static hands, reaches without touch, release, occluded contact, ego-motion and dropped frames. Keep test labels out of the input schema. Measure detection precision and recall per interaction, onset and release latency, calibration error and accepted seconds per raw hour. Retain counts of all rejection reasons. `pipeline.py:163–198` computes mining totals but reports only the post-mining denominator.

### Pose, geometry and tactile fusion

[`geometry_recovery.py:47–187, 207–251, 353–541`](src/tactile_spade/stage1/geometry_recovery.py) samples a seeded 778-point anatomical template, applies heuristic curl, always marks the right hand valid and follows time-based hand and object motions. Visual features are frame statistics plus scripted state. Retrieval uses four prototypes, color and aspect ratio, a category bonus and a bounded width fit. Novel recovery samples a primitive using metadata or defaults. A URI and a point count do not certify a loaded, watertight asset or MANO vertex correspondence. The articulated joint ramp never deforms the contact SDF. The supplied cap and box take the same novel-cylinder branch.

[`models.py:55–167, 184–259`](src/tactile_spade/stage1/models.py) contains real cross-attention layers. The pipeline constructs them without a trained checkpoint. Right-hand subsamples drive pooled modulators and a small translation correction. Rotation output and the learned direction head do not determine the final pose and forces. Directions come from the SDF, magnitude from a proximity curve, and object labels from nearest active right-hand samples. The pressure path splats Gaussians from the **same SDF** into UV space. Its encoder and image tokens are unused in inference. Agreement between these branches is largely expected under a shared geometric error.

[`fusion.py:78–204, 257–277`](src/tactile_spade/stage1/fusion.py) has useful ideas worth ablating individually. Percentile normalization, geometric support, curvature weighting and hysteresis are sensible ways to express weak supervision. Their current failure modes are specific.

1. A centroid reprojection residual is insensitive to much of the shape, orientation and scale. Empty usable masks yield 0 px. Interpenetration integrates depths with a fixed 8 × 10⁻⁵ m² per vertex and jitter uses right-hand second differences per frame. Both depend on sampling. Use area quadrature, visible silhouette boundaries, depth, landmarks, temporal residuals in physical units and explicit missing-evidence rejection.
2. One frame-wide visibility flag controls all vertices. A confidence heuristic depends on the worst penetration so far. Neither captures local occlusion or uncertainty. Clip-wide percentiles and centered smoothing also use future observations. Mark offline teachers explicitly and evaluate causal inference with its true latency.
3. Hand force is smoothed after masking, allowing load to bleed across release. Object force is separately normalized from pre-fusion data. Hand and object fields need signed action–reaction and moment checks after temporal processing. Reproject both from a common contact state and remask unsupported samples.

Use [EgoPressure](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhao_EgoPressure_A_Dataset_for_Hand_Pressure_and_Pose_Estimation_in_CVPR_2025_paper.pdf) as a reference for paired pose and planar pressure supervision. [EgoPHI](https://arxiv.org/abs/2608.13014) motivates object-side contact and force evaluation with instrumented objects. Establish the domain of each label separately. Curved contacts, tangential shear and full wrenches need corresponding measurements. Compare geometry alone, each trained prior, ungated fusion and calibrated fusion on disjoint subjects, objects and views. Report contact precision–recall, area-weighted calibration, patch position, relative load and timing by visibility and curvature. Include shuffled RGB and removed metadata controls.

## 5. Stage 2 | Retargeting, optimization and independent replay

### What to preserve and what to change

[`urdf_kinematics.py:75–233, 262–414`](src/tactile_spade/stage2/urdf_kinematics.py) provides a useful single-pass ancestor Jacobian, two FK implementations, joint limits, raw URDF hashing and per-taxel areas. The measured derivative agreement is worth preserving in CI across random poses. Portability is narrower than the integration guide suggests. The parser skips fixed joints and assumes parent-before-child traversal. Pads depend on contiguous IDs and ordering. A specific thumb joint, wrist names, finger names, palm link and pad indices appear throughout retargeting and policy code. The optional Pinocchio model is constructed but the dynamics path uses a diagonal approximation, heuristic gravity and linear damping. The dex-retargeting adapter imports classes and then builds a fixed grasp with reversed names for remapping. It never invokes a sequence retargeter.

A portable boundary needs a validated kinematic tree including fixed transforms, a separate actuator model, transmissions, passive or coupled joints, inertial origins, collision geometry, pad extrinsics, taxel area and calibration hashes. A floating wrist is a virtual base. Six free coordinates do not imply six independently realizable actuators. The first three generalized efforts have units N. Revolute efforts have units N·m. `contracts.py:91–95` calls every column torque. Preserve an explicit mapping from controller command to joint effort and test against a second embodiment before claiming generality.

[`tactile_mapping.py:40–114`](src/tactile_spade/stage2/tactile_mapping.py#L40) computes region-standardized Euclidean Gaussian averages and adds an entropic transport plan for unmatched regions with a fixed 0.35 blend. I found no empty rows or columns on the local Allegro. Row normalization preserves constants. If $p_r=W p_h$, preservation of integrated normal load for arbitrary pressure fields would require $A_r^\top W=A_h^\top$ under corresponding surface measures. Even this would leave orientation and moment unconstrained. Use area-weighted transfer with slack for missing fingers, normal compatibility and object-relative reachability. Report transported mass, unmatched mass, center-of-pressure shift and force/moment residual separately. Never require a missing contact to relocate when the robot cannot realize it.

### Why the current optimization permits forces at a distance

At fixed pad selection and linearization, [`sqp_retargeting.py:156–389`](src/tactile_spade/stage2/sqp_retargeting.py#L156) constructs a genuine convex QP. The key structural finding is its separability. With decision vector $x=(\Delta q,f)$, the Hessian is block diagonal. Grasp matrices occupy only force columns. Patch Jacobians occupy only configuration columns. The constraint rows also act on one block at a time. In simplified form the optimization is

$$
 \min_{\Delta q\in Q}\ L_{\rm patch}(\Delta q)+L_{\rm motion}(\Delta q)
 \quad+\quad \min_{f\in C}\ L_{\rm wrench}(f)+L_{\rm load}(f)+\lambda\|f\|^2 .
$$

Geometry affects the selected set, normals and grasp matrix before solving. Once those are fixed, force cannot change the optimizer's choice of joint displacement. This explains the cup ablation. It also identifies a computational opportunity. If this approximation remains as an initializer, solve its two small problems independently and benchmark them as such.

| Source | Consequence |
|---|---|
| Lines 179–212, 402–417 | Four primary pads are always active. Thumb targets use a fixed world-axis offset. Other targets derive from the robot's own projected centers. Human hand motion, object-side vertices, force directions and confidence never enter the patch objective. Only right-hand relative magnitude, reduced to pad means, transfers tactile load |
| Lines 235–254, 363–376 | A positive floor on active weights and a minimum 1.5 N total estimate encourage load even with no prior. The pressure term fits scalar normal-force targets. Sinkhorn transport cost is evaluated after solving. `w_tau` regularizes force. The logged wrench residual omits moments |
| Lines 265–307 | A common 0.12 step cap mixes metres and radians. The upper bound on the linearized change in active gap is at least 40 mm. It need not close a positive gap. Seven center pairs cannot establish mesh self-clearance. No force–indentation relation or complementarity is enforced |
| Lines 310–360, 433–463 | Conservative friction facets and unilateral bounds are useful. OSQP status is unchecked. A fallback can invent forces. An estimated acceleration uses 30² and a blended linearization state, then efforts are clipped. Velocity limits, complete dynamics and post-clip equilibrium are absent from feasibility |
| `stage2/pipeline.py:60–86` | With default mass-major grid and maximum three hypotheses, the tested pairs are (0.08, 0.35), (0.20, 0.55), (0.45, 0.80) in kg and unitless friction. The 0.85 kg row is skipped. First pass terminates the search, confounding mass with friction |

There is one linearization per frame, no within-frame convergence test and no ten-frame optimization. The smoothness linear term favors following the previous displacement. It does not use a complete time history of solved accelerations. A mixed wrench norm also adds squared newtons and squared newton-metres without a characteristic length or noise model. Normalize by uncertainty or explicitly use $[F,M/\ell]$, report both native units and disclose $\ell$.

### Recommended formulation and solver strategy

Use kinematic tracking and patch matching as a warm start. Estimate contact modes including free space and external supports. For each plausible mode, optimize a short horizon over base and joint state, velocity, actuator inputs, object state and contact variables. For forces on the object use robot balance $M\dot v+h=B u-J^\top f+J_{\rm ext}^\top f_{\rm ext}$. Include object balance and measured support terms, joint and actuator range, speed, effort and rate bounds, and swept collision clearance.

- Choose **one consistent contact law per interface**. For rigid contact use nonnegative gap and compressive force with complementarity or a bounded relaxation. For a compliant pad use indentation, rate and internal shear state to predict traction, and enforce zero unsupported force. Do not simultaneously require nonpenetration of a nominal soft surface and positive indentation of that same surface.
- Recompute closest features and grasp maps, include sensitivities of load to displacement or explicit contact compatibility constraints, use trust regions and check the nonlinear residual after each candidate step. Penalize contact drift, area-normalized pressure shape, absolute load where measured, motion jerk, effort and slack. Keep friction dissipation and slip direction consistent. Test numerical derivatives at contact transitions.
- Start with fixed-mode sequential convexification and warm-started sparse QPs. Compare one-step, iterated and short-horizon variants under a common time budget. Retain uncertainty over mass and friction, test sensitivity on unseen combinations and distinguish robust feasibility from a single favorable draw. Log primal and dual residuals, maximum violations after reconstruction, iterations, conditioning and rejection reason.

### Replay currently supplies its own evidence

[`physics_verifier.py:137–235`](src/tactile_spade/stage2/physics_verifier.py#L137) cancels effective feedforward torque from the acceleration calculation and blends simulated positions and velocities 35% toward desired values each substep. Actual hand contact reactions do not govern that update. Given a pooled friction check on planned forces, the object gets the planned net force plus a spring and damper toward the reference. Its rotation gets scaled planned moment, attitude tracking and damping. Only the alternative branch uses the tactile wrench to move it. Pooled friction capacity cannot demonstrate simultaneous local contact.

[Lines 250–315](src/tactile_spade/stage2/physics_verifier.py#L250) then replace low-pressure output with planned forces divided by a mean pad area and written across matching link IDs. Several palm pads share a link. The contact-duration test thresholds the result at 1 Pa over **all** frames. Even legitimate approach and release phases can reduce admission. At higher pressure, the logged tactile wrench may still differ from the wrench driving the body. Saturation is counted above 115% of the limit despite earlier clipping. The joint log stores the last command, and object articulation is copied from the human episode.

**Replace the gate with blind forward replay.** Initialize from measured state once. Expose only time-stamped controller commands, exogenous disturbances and environment parameters to the simulator. Keep future reference object poses, solver forces and desired contact locations exclusively in an external evaluator. Controller joint references are permissible. External object assistance must be explicitly modeled, measured and reported. Use the same solved reaction on both bodies, retain all substep impulses and render sensor measurements from those contacts. Keep assisted trajectories in a separate diagnostics tier.

Require sustained goal completion after any support is removed, phase-specific contact recall and free-space precision, peak and integrated overload, contact gap, slip distance, effort saturation, object pose error and independent force and moment closure. Include displaced hand, open hand, absent object, zero friction, gravity change, torque-limited grasp, fixed support and release controls. A change in reference after freezing commands must leave the simulated state unchanged.

### Calibration and dimensional consistency

[`compliant_tactile.py:78–162`](src/tactile_spade/stage2/compliant_tactile.py#L78) has a useful vectorized relative velocity, area integration and full moment accumulator. Its pressure law is $p=K\delta^{3/2}\max(0.1,1+\alpha\dot\delta)$. Thus $K$ has units $\mathrm{Pa}\,\mathrm{m}^{-3/2}$, $\alpha$ s/m, and the multiplier of tangential speed Pa·s/m. These are effective response parameters. Substituting a bulk Young's modulus in Pa alters the dimensional meaning.

At the default $K=180{,}000$, **2 mm** static indentation gives **16.1 Pa**, about **0.0052 N** on a uniformly loaded 18 × 18 mm pad. Even **6 mm** yields only **83.7 Pa**. Four such pads at 6 mm and $\mu=0.55$ would carry at most about **0.060 N** in ideal vertical shear, versus **0.785 N** weight for 80 g. This scale check assumes four lateral pads. The configured 150 Pa noise standard deviation exceeds those pressures. In contrast, the fallback produces kilopascals. A velocity-only shear law gives zero shear at exact rest, so sustained static grip requires a sticking state, a constraint solver or measurable creep. Top-32 pressure-ranked samples also discard force and moment carried elsewhere.

[`calibration.py:38–145`](src/tactile_spade/stage2/calibration.py#L38) fits fifty synthetic radial indentation fields to a nearby power law with exponent 1.52. The stored shape, physical robot and Drake engine do not generate the reference. The same fields are scored after fitting, using normalized pressure transport. Shear saturates easily at the low pressure scale, limiting identification of the velocity coefficient. The CLI records the score without applying the fitted parameters to the replay layer. The reported 0.0006 is a useful numerical sanity check only.

Calibrate with a fixture covering known normal loads, different probe radii, shear ramps through breakaway, speed sweeps, loading and unloading, dwell, temperature and replacement pads. Fit sensor gain, offsets, crosstalk, drift, hysteresis, delay and saturation separately from mechanics. Use held-out materials and sessions, a calibrated reference load cell and registered contact images. Compare raw pressure and integrated force, moment, center of pressure, onset, unloading and slip. Keep per-device dead channels persistent during an episode, separate from transient noise. Run an independent contact implementation as a model discrepancy check alongside physical calibration.

## 6. Stage 3 | Visual synthesis, retrieval and the missing join

**The highest-priority learning fix is deterministic pairing.** [`stage4/orchestrator.py:27–36, 128–198, 303–369`](src/tactile_spade/stage4/orchestrator.py#L303) stores flattened transitions without episode, environment or time keys. After sampling targets from several buffers, it picks one independently random visual clip, discards the accompanying episode and draws random frame indices for the batch. Even a flawless video generator would provide unrelated supervision. The easiest way to reduce this loss is to ignore RGB. A small clean-versus-stylized action gap is consistent with that failure.

There is a second temporal mismatch. Replay observations are pre-action. The rendered trajectory logs environment zero *after* stepping. Data collection stores teacher action as the imitation target while the next state follows a mixture of executed teacher and student actions plus perturbation. The executed action is absent from the batch. The student cannot distinguish two different next states from the same current observation. Training and the fidelity suite compare tactile predictions with time $t$, whereas the environment reward compares them with post-action truth. Define three separate losses for estimation at $t$, imitation of $u_t^{teacher}$, and forecasting conditioned on $u_t^{exec}$.

### Renderer and audit

- [`stage3/control_exporter.py:35–165`](src/tactile_spade/stage3/control_exporter.py#L35) centers the camera on the object every frame, draws one 42 mm radius sphere for any object and shades discs at link origins. It cannot reproduce object orientation, silhouette changes, articulation, true self-occlusion or a calibrated head camera. The normal pipeline uses 96 × 128 images, taking a prefix of a 30 Hz trajectory and labeling it 16 Hz. The control spec requests 480p and names remote MP4 paths without creating the corresponding media.
- [`cosmos_bridge.py:25–163`](src/tactile_spade/stage3/cosmos_bridge.py#L25) samples four prompts and applies local segmentation colors, background texture, shading and noise. The stored endpoint and control weights do not drive inference. A separate [HTTP connector](src/tactile_spade/v2/connectors.py#L186) can POST a transfer request, but v1 never consumes it, and its predict and reason URLs do not implement calls. This is useful synthetic augmentation infrastructure. Live model quality and even the end-to-end media transaction remain untested.
- [`hallucination_audit.py:34–151`](src/tactile_spade/stage3/hallucination_audit.py#L34) uses a ground-truth background region, thresholds foreground, compares union-mask centroids, checks intensity on known fingertips and mixes overlapping scores. No measured contact signal, independent instance association, dense flow or learned reasoning verifier enters the decision. A shifted image test detects a gross translation. The silhouette control in section 2 removes the task information while preserving those features.
- [`pipeline.py:53–128, 168–204`](src/tactile_spade/stage3/pipeline.py#L53) has two worker threads and a priority heap. Initial draining is serial. Training submits jobs directly and overlaps fast student updates, then waits at `collect_async_results(block=True)`. The initial audit summary feeds the CLI phase gate. Empty audit batches return 100% and an empty visual buffer produces a zero gap. Missing evidence should be unscored.

**Acceptance design.** Render from calibrated camera trajectories with real visual and collision assets, depth in metres, link and object IDs, projected contact patches, motion vectors and visibility. Preserve physical state and record any allowed appearance intervention. A prompt changing friction, shape, articulation or motion requires a new simulated trajectory and labels. Route media through a versioned adapter with actual payload checksums, request IDs, retry state, returned timestamps and model revision. Audit per-instance masks, keypoint and depth residuals, forward–backward flow, contact onset and release, digit identity and perceptual realism. Blindly score a negative set including temporal shifts, missing digits, altered object geometry, silhouettes, reversed contact order and visual slip under static pressure. Estimate false accepts and false rejects against human adjudication.

### Retrieval

[`corpus_index.py:41–100, 103–232`](src/tactile_spade/stage3/corpus_index.py#L41) combines 16 pad means, four FFT bins on six wrench components and a 33-entry grasp vector. The heuristic can emit only five classes. Different force and moment units share a spectral norm, frequencies lack physical time calibration, and averaging discards contact order. Occlusion defaults to 0.18. SQL metadata persists but the searchable vectors, entries and seed sampler are in memory. Reopening a database cannot reconstruct that sampler. Similarity search scans and sorts all entries.

Start with a persisted, versioned exact-search baseline. Measure retrieval of held-out slip, torque reversal, regrasp and fragile-load events using recall at k and top-k diversity. Add phase-aware pressure paths, force and moment spectra in Hz with separate scales, patch graphs and uncertainty. Move to approximate retrieval only when exact recall and latency have been measured. The designer currently samples a random entry and consumes three scalar features and an ID. Stronger retrieval has value only if the downstream task constructor actually uses the retrieved geometry, controller and failure evidence.

## 7. Stage 4 | Is the curriculum teaching manipulation?

[SPADE](https://arxiv.org/abs/2608.19197) uses executable environments, memory and a hinted-versus-unhinted performance gap to guide the designer. In robots, access to privileged physics can create an irreducible information advantage. A high gap can reflect poor sensing, inconsistent verification or simulator artifacts. The research objective should be **improvement on independent tasks per unit of training cost**, subject to safety constraints. Regret is a candidate acquisition signal for that objective.

### The substrate dominates the task

[`env_contract.py:161–225, 307–495`](src/tactile_spade/stage4/env_contract.py#L307) computes an SDF contact layer, then overlays a grip law based on mean finger flexion and sampled stiffness. It paints four uniform fingertip regions, overwrites contact slots 0–3 above a flexion threshold, and moves the object toward wrist velocity when estimated friction exceeds 85% of the effective weight. Otherwise it moves toward a fixed falling velocity. The force sum uses the overwritten contacts while the moment uses the original SDF result. Object acceleration follows neither. Three synthetic fingertips push in one x direction and one in the other. A net lateral load can coexist with a stationary object.

There is no integrated actuator dynamics in this step. The update applies normalized displacements to both revolute and prismatic coordinates. At 30 Hz a full 0.12 m wrist step is 3.6 m/s, above the local URDF's 2 m/s translational speed limit. `env.tau` remains zero. The rollout exporter [`orchestrator.py:158–231`](src/tactile_spade/stage4/orchestrator.py#L158) logs those zeros, constant +x normals, active link ID 7, no articulation, default damping and fixed replay errors of 0.002 m and 0.02 rad in a `VerifiedRobotEpisode`. It does not call the Stage 2 verifier. This type cannot be used as proof of verification.

Two benchmark names especially overstate task content. [`canonical_envs.py:60–82, 112–134`](src/tactile_spade/stage4/canonical_envs.py#L60) defines blind reorientation as a translational lift without orientation success, and deformability as a cylinder with stiffness variation. Detent motion compares a velocity-based expression to a torque threshold. The disturbance loses its direction when reduced to a norm. Success needs task-specific state, a physically coupled state transition and a separate verifier.

A quantitative sanity check reveals why overpressure can look excellent. The artificial tip contribution is capped at $26\times2/(4\times0.0012)=10{,}833$ Pa, below the lowest original designer bin of 13,500 Pa and the fragile cup limit of 14,000 Pa. This bound applies to the artificial component. The separate SDF term must be assessed independently. Verify that each safety criterion can be violated by a physically admissible stress case, then measure detection sensitivity before claiming prevention.

### Teacher, student and acquisition objective

- **Teacher.** [`policies.py:111–182`](src/tactile_spade/stage4/policies.py#L111) inverts the same grip relation using exact parameters and goal state and returns several current ground-truth tensors as predictions. The residual has a neural actor and critic. [`orchestrator.py:234–254`](src/tactile_spade/stage4/orchestrator.py#L234) regresses value onto immediate reward and penalizes distance from the analytical prior. There is no policy likelihood ratio, advantage-weighted return optimization or PPO update. Call it a privileged analytical teacher with a regularized residual. Establish feasibility separately using saved successful trajectories and independent replay.
- **Student.** [`policies.py:185–352`](src/tactile_spade/stage4/policies.py#L185) genuinely trains a conditional flow field for a single action with pose, pressure, contact, force and latent losses. Inference starts at zero despite a Gaussian training base. This yields a deterministic control path. Tactile inputs collapse 1,024 values to 16 means, discarding sub-pad slip and pressure-center motion. `visual_feat` contains perturbed simulator object position, goal delta, velocity and a task flag. The student does not read `obj_state_priv`, but that key remains in the observation dictionary. No vision model is shown producing the ten state features at deployment. The vision-only switch zeros touch while retaining proprioception and synthetic state.
- **Designer.** [`designer.py:182–208, 296–347, 443–509`](src/tactile_spade/stage4/designer.py#L182) implements a six-input MLP, four categorical heads, group-normalized advantages, a clipped likelihood objective and reference penalty. It chooses among $5\times4^3=320$ nominal tuples before deterministic adjustments and random draws. Generated Python mostly returns a scene dictionary. This bounded action space is a strength for controlled experiments. Compare exact categorical KL and a contextual bandit or explicit stratified sampler before investing in a code-generating foundation model.
- **Regret.** [`designer.py:93–144, 408–440`](src/tactile_spade/stage4/designer.py#L408) independently resets teacher and student, clips a transformed mean step reward and calls a teacher score ≥0.75 feasible. That corresponds to mean step reward ≥0.5125. For a lift with no penalties, a constant 6 cm miss earns $e^{-0.6}\approx0.549$, clearing the threshold while missing the 3.5 cm success tolerance. Tactile errors already affect reward and then amplify the gap. Separate task feasibility, safety and prediction error, pair initial conditions and disturbances, and estimate variance before ranking.
- **Memory.** [`memory.py:30–121`](src/tactile_spade/stage4/memory.py#L30) mixes parameter midpoints, tags and a character histogram. Entropy combines families and tags, including multiple tags per instance. It can rise with annotation density. Previous frontier batches become a 12-buffer history, with no direct historical trajectories from the human-derived corpus. Duplicates within a group see the same prior memory. Track unique canonical scene hashes, realized behavior, failure classes, stale regret and improvement on revisit. Deduplicate within each batch.

### Observability and governance

[`anti_hacking.py:94–236`](src/tactile_spade/stage4/anti_hacking.py#L94) checks hint shape, bounds and text length. It does not perform a behavioral hint ablation. The probing check verifies reset flags. The system-ID probe standardizes before splitting, fits 104 features plus intercept to 24 examples at B=32 and tests on eight. It accepts the best active R² except for a special fragility veto, returns success on very small batches and skips essentially constant targets. Fragility is constant within a generated scene, so this cannot rule out ambiguity across otherwise indistinguishable scenes. The exploratory commands themselves are not checked against a measured force budget.

Form matched scene pairs differing only in a hidden property. Ask whether a safe exploratory policy can distinguish the cases **before** different actions become necessary. Evaluate repeated grouped splits with train-only preprocessing and held-out predictive intervals for decision-relevant quantities such as friction margin. A separately unidentifiable mass and friction may still allow a reliable grip decision. Where no safe distinguishing action exists, require a conservative common policy or exclude the scene from learnable regret. Run true hint dropout and shuffled-hint trials.

[`designer.py:62–89`](src/tactile_spade/stage4/designer.py#L62) executes generated Python in process with restricted builtins, Torch and the base class. AST rules and 50 random steps are useful lint and smoke tests. They provide neither a resource boundary nor a trusted reward. Prefer the typed v2 representation, validate units, IDs, bounds, assets and allowed state changes, and keep verification external. Isolate any remaining untrusted execution in disposable resource-limited workers with no credentials, network or hardware access.

A practical designer objective is a conservative estimate of paired task regret times **measured learning progress** on a fresh sample of the same skill, plus novelty, minus compute cost. Require separate hard gates for physical feasibility, safety, label integrity and observability. Use a small exploration fraction for uncertain candidates. Revisit failures after updates, penalize persistent impossible gaps and monitor forgetting against a frozen reference distribution. Compare this design with the existing regret rule before adopting it.

<a id="model"></a>

## 8. The generative model the project still needs

[Cosmos Policy](https://arxiv.org/abs/2601.16163) is an instructive precedent for encoding robot actions and future observations or values in a pretrained video diffusion process. Visual restyling, inverse estimation from human footage, an action policy and a predictive world model answer different questions. Performance in one does not validate the others. In TactEgo, the promising extension is **jointly sampled, physically cross-checkable futures** for embodied interaction.

### Current coverage and target representation

| Quantity | Current learning path | Required trajectory target and checks |
|---|---|---|
| Egocentric video | Optional single-frame convolutional input, procedural augmentation | Causal calibrated image history, ego-motion and intrinsics. Future visual latents with occlusion and contact consistency |
| Joint state and action | v1 predicts next `q` and a normalized displacement plus stiffness. v2 predicts a chunk | Ordered base pose and twist, actuated `q, qd`, actual commands, control mode, latency and sensor state. Evaluate multi-step FK and limits |
| Actuator load | Stage 2 command log, zero Stage 4 effort, no trained effort head | Separate required generalized effort, command, measured motor current or torque and uncertainty. Evaluate load, peaks, impulse and power per actuator |
| Tactile pressure | Current 1,024-output regression from collapsed pad features | Native-rate pad fields with areas, layout, clipping, validity, shear where available, and separate pre-sensor versus measured channels |
| Contact topology | Human point fields in Stage 1, 32 ranked robot slots in v1, 16 force slots in v2 | Persistent robot and object surface fields plus sparse contact edges. Evaluate surface localization, active area, patch count, sliding and transitions |
| Object wrench | Stored and used by teacher. Benchmark sums predicted forces and appends zero moments | Full contact-derived wrench plus independently supervised six-axis observations after frame, offset, gravity and inertia compensation. Score force and moment separately |

### A staged model design

1. **Define the conditioning boundary.** At time $t$ expose only past and present RGB, calibration, proprioception, available tactile history, action history, task and embodiment. Use explicit modality masks and time since last valid sample. Separate teacher-only fields in the loader. Train an action policy $\pi(u_{t:t+H-1}\mid h_t,g)$ and a dynamics model $p(y_{t+1:t+H}\mid h_t,u_{t:t+H-1})$ with a shared encoder if justified. Here $y$ includes visual latents, base and joint state, effort, pressure, contact graph, object pose and wrench. The dynamics target must follow the executed action. Forecasts under alternate actions require alternate rollouts.
2. **Start with synchronized windows.** As a proposed baseline use 16 control intervals at 30 Hz, about 0.53 s, with up to 128 tactile samples at 240 Hz and time-indexed camera tokens. Preserve substep peaks and impulse. Resample using actual time, anti-alias before decimation and include clock uncertainty and dropped-sample masks. Separate offline smoothed labels from online features. Keep the native data for latency studies.
3. **Encode morphology and material.** Tokenize links and joints using type, axis, limits, ancestry, local frames and actuator map. Use spatial pad features and taxel coordinates, an object surface encoder and sparse cross-attention near feasible interactions. Keep a small global branch for distant context and new contacts. Predict occupancy, signed slip, normal pressure, shear and correspondence separately. A hierarchical patch decoder can refine to vertices with shared area-aware weights and a defined background class.
4. **Train coupled futures.** Establish a deterministic temporal baseline first. Then compare action-only flow, action-conditioned sensor prediction and joint latent diffusion or flow with a shared stochastic sample across channels. Use a distribution consistent with training at sampling time. Predict sparse contact events with a discrete likelihood and conditional continuous loads with a zero-contact component. Train with missing-label masks, calibrated uncertainty, time weighting around transients and modality-specific scales. A human relative field should never enter the absolute torque or pressure loss as a measurement.
5. **Constrain and challenge the model.** Integrate traction to predict wrench, map forces to generalized loads, and compare independently measured quantities. Penalize unsupported pressure, friction excess, power inconsistency, kinematic drift and impulse residuals. Normalize units by measured noise. A consistency loss between two heads with the same erroneous target is insufficient. Keep held-out sensor and trajectory tests. Evaluate stochastic calibration with a proper score such as the energy score, interval coverage and sharpness, plus task outcomes. Do not select the best sample using future truth.
6. **Close the loop.** Sample candidate actions, roll them through the action-conditioned model and score completion, adverse-tail load, uncertainty and compute cost. Use a separately validated low-level controller with fresh feedback. Measure useful prediction horizon by comparing open-loop errors and receding-horizon decisions under interventions. Keep expensive image generation off the real-time path. Validate whether video pretraining buys success or data efficiency at the same compute budget before scaling it.

The existing [`v2/connectors.py:243–422`](src/tactile_spade/v2/connectors.py#L243) provides a convolutional encoder, four-token transformer, GRU cell, chunk flow and latent predictor. Training resets memory by omitting prior state and defaults to matching the **current** detached fused token if a future target is missing. [`closed_loop_v2.py:164–190`](src/tactile_spade/v2/closed_loop_v2.py#L164) fits 12 updates to a fixed random batch of eight examples per domain, using input pressure as target, random language, actions and forces. The policy expects 1,024 taxels while the humanoid defines 512. Loss reduction shows optimization works on that batch. It gives no evidence of temporal prediction, cross-embodiment transfer or language grounding. Require temporally adjacent targets, carried memory with episode masks, held-out predictions, action-shuffle controls and deterministic checkpoint reload before calling this a world model.

<a id="safety"></a>

## 9. v2 | Scene semantics, whole-body control and safety

### Scene descriptions and backend fidelity

[`scene_ir.py:49–122`](src/tactile_spade/v2/scene_ir.py#L49) is the best starting point for a common design language. Version it, reject extra or inconsistent fields, enforce unique IDs, valid target references, positive physical quantities and coherent units. Preserve explicit object pose, inertia, articulation, collision groups, supports, sensor transforms, task predicates and contact semantics. Validate each exported representation against the original scene, with an explicit list of unsupported features.

| Path | What executes | Required verification |
|---|---|---|
| OpenUSD / Newton | `scene_ir.py:129–228` writes a robot transform with URDF metadata, primitive objects and custom attributes. `backends.py:79–225` checks text, detects Warp import and performs its own velocity-following rollout | Load through the native engine, instantiate the robot and actual joints, validate gravity vector and magnitude, contact geometry and material support, step commanded actuators |
| MJCF / MuJoCo | `scene_ir.py:235–340` creates a robot base with wrist sites, primitive bodies and sensors. Optional native XML compilation precedes custom integration in `backends.py:251–352` | Check joint units, orientation, actuation, actual tactile sites and articulation constraints after import. Record native state and contact impulses through time |
| Drake | `scene_ir.py:347–392` emits collision models. `backends.py:355–372` parses XML and generates two similar radial fields from the same Newton-side peak | Run a physical contact query on independently configured bodies and integrate the returned traction surface in a common frame |

The [sim-to-sim gate](src/tactile_spade/v2/backends.py#L408) compares positions and force magnitudes. Both force trajectories use effectively the same formula $[0.25 f_n,0,\min(\mu f_n,mg)]$. The MJCF articulation check permits motion for any nonnegative capacity. Matching failures count as agreement, wipe tasks bypass success agreement, and the gate ignores joint trajectory disagreement, vector direction, moments, pressure shape, tears and damage. The negative test adds 0.12 m to the score. This verifies threshold plumbing. The [three-domain report](data/v2_demo/v2_architecture_report.json) shows zero relative force disagreement and essentially identical 0.002892 pressure scores. Shared construction explains those numbers. `closed_loop_v2.py:142–164` records the gate and continues regardless of its outcome.

Require independent integrators, the same initial conditions and actuator commands, explicit native-runtime attestations and perturbations of actual scene parameters. Compare normal and tangential impulses, object state, articulation, penetration, failure class and sensor residuals with measured repeatability bounds. Agreement and task success should be separate gates. A shared bias can survive both engines, so also compare to physical traces.

### Planning and embodiment

- [`hierarchical_planner.py:183–203, 229–378`](src/tactile_spade/v2/hierarchical_planner.py#L333) constructs useful subgoal records. Execution checks symbolic preconditions, scores random small state increments using a discriminator trained to separate small from large random increments, and applies declared effects. Loading the plate marks it clean. No controller demonstrates that outcome. Have subgoals return measured postconditions, residuals and a timeout, and require observed scene updates before subsequent skills. Evaluate replanning after a forced failure.
- [`humanoid_bimanual.py:73–81`](src/tactile_spade/v2/humanoid_bimanual.py#L73) uses `J_all[pad_id, :, arm_cols]`. The local selection produced **12 × 3** including right leg columns. The resulting 12 × 12 Gram matrix has rank at most three. At the planner's shoulder and elbow pose the returned manipulability was zero although the underlying positional singular values were approximately 0.527, 0.472 and 0.162. Select the palm's arm ancestors using `J_all[pad_id][:, arm_cols]` and compute the singular-value product. Solve reach IK and collision checks for each stance. Translation of an unchanged posture alone cannot identify the best reach.
- [`humanoid_bimanual.py:140–245`](src/tactile_spade/v2/humanoid_bimanual.py#L140) alternates palm IK and a 12-variable hand/foot force QP. The reported bimanual residual is linear force only. The balance point is a positive weighted average of foot origins checked against their expanded bounding rectangle. It is inside by construction for feasible positive vertical loads. Enforce full centroidal force **and moment** balance including the payload, contact wrench bounds, center-of-pressure constraints, foot kinematics, actual link inertial centers and actuator limits. Test a slowly increasing off-axis payload that should become infeasible.
- [`multiphysics.py:84–146, 182–209, 247–268`](src/tactile_spade/v2/multiphysics.py#L84) contains a particle stretch and tear model, local algebraic stress law and pressure/speed-dependent film depletion. Cloth handle reaction uses weight and payload. These can generate controlled stress cases. Mesh and timestep convergence, two-way reaction coupling, material identification, deformation history and validation against displacement and reaction measurements are missing. Keep each mechanism behind a capability flag.

### Command filter and real-to-sim feedback

[`safety_and_real2sim.py:73–162`](src/tactile_spade/v2/safety_and_real2sim.py#L73) constrains normalized velocity and grip coordinates with fixed sensitivities. In the reproduced test, the remote center of motion (RCM) deviation equals its 0.5 mm limit, forcing lateral action to zero. A zero moment point (ZMP) of 0.13 m against a 0.12 m upper bound requires lateral action ≤−0.17. Both constraints cannot hold. Checking each row for reversed bounds misses the conflict between rows. `res.x` is accepted whenever finite. The same pattern appears in Stage 2 and the bimanual QP.

[OSQP distinguishes solved, infeasible, inaccurate and timeout states](https://osqp.org/docs/interfaces/status_values.html). Require an explicit status policy, solver residual checks and independent verification of **every** original bound and final command after conversion. Infeasible, late, stale, missing, nonfinite or out-of-range results must inhibit normal dispatch and trigger a separately engineered, state-dependent protective response. Clipping the original command or sending a universal zero is insufficient. Test fault injection at the controller boundary, including command mapping, communication loss, saturation and watchdog expiry. Require an independent physical stop and a reviewed hazard analysis before powered trials.

A [control barrier function guarantee](https://arxiv.org/abs/1609.06408) depends on the model, admissible controls and forward invariance conditions. Fixed sensitivities do not establish those conditions for the actual plant. The filter defaults to four action semantics with grip at index 3. In v1 that coordinate is wrist rotation, and the humanoid uses a different 32-coordinate vector. The demo tests snapshots and never closes the feedback loop around the policy and plant. [`surgical_precision.py:108–171`](src/tactile_spade/v2/surgical_precision.py#L108) has useful geometric RCM and static wrench-transport calculations. Filter lag, tool acceleration, port reactions, shaft flexure and unobserved contacts confound tip inference. A hand-selected aligned shaft and thresholded stress estimate support only a synthetic geometry test. There is no basis here for clinical safety claims.

The “real” kitchen log in [`closed_loop_v2.py:210–229`](src/tactile_spade/v2/closed_loop_v2.py#L210) is generated with constant indentation velocity 0.08 m/s and shear equal to 0.31 times normal force. Only $K(1+0.08\alpha)$ is identifiable from that pressure trace. [`safety_and_real2sim.py:210–279`](src/tactile_spade/v2/safety_and_real2sim.py#L210) uses a percentile of shear/normal ratios and evaluates shear with `min(mu * fn_real, ft_real)`, which includes the target itself. A sub-limit ratio gives a friction lower bound. The fitted effective coefficient is written into a bulk modulus field. Regret, feasibility and observability are assigned constants. Use independently excited traces, held-out shear prediction, slip annotations, confidence intervals, a calibrated scene version and a measured before/after replay. Keep the original failure as a permanent regression case.

## 10. Scale, data integrity and reproducibility

### Reconstructability comes first

An offline `uv build --wheel` using tracked source and project metadata failed with `OSError: Readme file does not exist: spec.md`. [`pyproject.toml`](pyproject.toml) points to a missing root file. [`.gitignore`](.gitignore) excludes both local URDFs and the local design document, while 59 bytecode files and 1,199 data files are tracked. The fresh-checkout problem persists after fixing the README reference because Stage 2 resolves its asset from the working directory and v2 expects a repository-relative file. Package licensed fixtures or a checksummed asset retrieval manifest, resolve resources independently of working directory, lock the environment including the solver API, and exercise a fresh wheel outside the source tree. Separate published run artifacts from small deterministic test fixtures.

In [`contracts.py:48–77, 114–155`](src/tactile_spade/contracts.py#L48), many checks use `assert`, which can disappear in optimized Python. Shape checks miss unit-vector norms, NaNs, rotations, complete dtype checks, timing, hand validity, pressure-grid equivalence, effort limits, geometry identity and source consistency. Hard-coded 778 and 128 dimensions conflict with nominal configuration freedom. Object joint state can be absent for an articulated object. The visual clip lacks a comparable validator. Range checks alone cannot distinguish relative values from a small force in newtons.

[`storage.py:36–54, 152–206, 244–292`](src/tactile_spade/storage.py#L36) overwrites Zarr groups and reads, filters and rewrites a full Parquet manifest per episode. Concurrent producers risk lost rows and partial groups. Inserting 25,000 unique episodes this way rewrites about **312.5 million row instances**. The visual store has no symmetric clip reader, no frame map and no saved clean RGB array. In-memory Stage 4 trajectories are submitted for rendering without persisting their robot parents. IDs based on iteration, counter and memory length can recur across runs. The roadmap store contains 70 visual rows while a fresh six-iteration, four-input run with two submissions each iteration would schedule at most 16 clips. Treat the directory as a mixed collection. The files do not establish when or how each additional row arose.

**Minimum data contract for training**

| Record | Required fields and invariant |
|---|---|
| Run and derivation | Immutable run, source, episode, variant and parent IDs, code/config/checkpoint hashes, backend actually executed, asset and sensor hashes, random seeds, data rights and split. Reject dangling parents and cross-split derivatives |
| Time and frames | Monotonic hardware timestamps, exposure and command intervals, clock transforms with uncertainty, per-stream rates and units, pose graph and wrench reference point. Store render-to-source frame mapping and causal availability |
| Robot and control | Joint and actuator names, types, axis frames, units, transmissions, measured and desired states, executed and teacher inputs, saturation, limits and latency. A missing effort is masked, never silently zero |
| Geometry and touch | Versioned meshes and correspondence, calibrated areas and normals, active edge IDs, raw channels, physical traction, observed pressure, missing/dead masks, valid contact mode and residual wrench beyond sparse storage |
| Evidence | Per-field origin such as measured, inferred, optimized, simulated, assisted or stylized. Store confidence, calibration set, solver status, residuals, all rejection reasons and unmodified raw data |

Use content-addressed immutable shards, a validated staging area and a committed manifest snapshot. Partition by run and split, aggregate rows in batches and use one transactional publisher or conditional commits. Persist rejected examples and provenance without exposing them as truth. Make writes idempotent. Test restart after partial writes, duplicate delivery, reordered workers, mismatched versions and absent parents. For egocentric footage, track permissions for people and locations, redaction, retention and deletion through derived assets and model datasets.

### Capacity and performance

The target of 1,000 raw video hours/day is **41.67× real time**, or **1,250 input frames/s** at 30 Hz across the cluster. At 5 Hz mining the detector sees about 208 sampled frames/s. Uncompressed 1080p RGB8 is 6.22 MB/frame, about 7.78 GB/s if all frames are materialized, before additional copies. This is a decoded memory budget. Codec, sampling and placement determine network traffic.

For retained fraction $r$, average attempted hypotheses $k$, per-frame time $s$ seconds and effective utilization $u$, the minimum equivalent serial solver workers are $1250rks/u$. At $s=0.005$, $r=0.2$, $k=3$ and $u=0.7$, that is **5.36 workers**, rounded up to six for just the solve stage. This example excludes perception, verification, queuing and retries. The reported timing is for the selected attempt's inner frame loop. Measure actual service times and selectivity at every boundary.

A 36-frame fixture's Zarr shapes imply approximately 239 kB of human arrays and 9.8 kB of robot arrays per control frame before compression. At full retention and 30 Hz, that is about **25.8 TB plus 1.06 TB per 1,000 hours**. Four seconds of 832 × 480 controls at 16 Hz using RGB8, float32 depth and byte segmentation and edge maps occupy about **230 MB** before compression. At 16 environments and 100 variants each, that is **368 GB per iteration** for these arrays alone if duplicated. Share geometry controls across visual variants, store static meshes once with poses, benchmark compression by modality, and choose chunks around the training window. Include decode cost and actual training examples/s in the trade-off.

The current fast path cannot establish those rates.

- `stage1/pipeline.py:159–188` materializes streams and clips, calls Ray `take_all()` on large artifacts and silently retries locally on any exception. Bound the decode queue, retain worker-local models, partition by source, emit references and report explicit fallbacks. Avoid cross-worker manifest mutation.
- `stage2/pipeline.py:88–103` is serial over episodes. The verifier initializes batch size one, synchronizes scalar results and moves rotation updates through NumPy. Torch FK rebuilds constants inside the joint loop. Cache device buffers, batch by morphology and contact mode, keep integration on device, reuse solver structure where valid and profile data movement before rewriting kernels.
- `cli.py:27–40, 91, 108–116` times a zero-action Stage 4 step loop, using 2,048 environments × 15 steps in the pipeline. It runs eight candidates, admits up to four, uses 32 evaluation environments and submits at most two short clips per iteration. The YAML's 64 candidates, 16 admissions, 256 rollouts and 100 clips per environment describe a different workload. The 40/35/25 fractions do not allocate resources. Benchmark both the surrogate and independent replay, separately from end-to-end throughput.
- `config.py:192–234` and [`v2/integrations.py:158–303`](src/tactile_spade/v2/integrations.py#L158) expose options and checks. File existence can produce `loaded`, import presence or endpoint credentials can produce `LIVE`. The normal CLI paths do not wire the integration manifest through the full pipeline. Only the OpenAI-compatible branch actually requests remote plans in `v2/connectors.py:79–131`, with silent local fallback. Record requested versus resolved backend and a successful fixture inference. In validation mode, fail explicitly if the requested backend did not execute.

Separate physics, visual jobs and policy training through bounded durable queues, backpressure, job leases, retries, age limits and immutable model versions. Measure queue depth, p50/p95/p99 service time, failed and retried work, GPU memory, host copies, utilization, raw hours/day, **independently accepted seconds/day**, and cost per useful transition. Size workers by measured arrival and service rates. Require sustained load with restart and slow-renderer tests. At 30 Hz the entire online observation-to-command budget is 33.3 ms. Record latency tails and missed deadlines independently of offline throughput.

<a id="evaluation"></a>

## 11. Benchmark audit and replacement evidence

The [demo dashboard](data/demo_run/telemetry_dashboard.md) and [roadmap dashboard](data/roadmap_verification/telemetry_dashboard.json) are separate historical runs. My fresh end-to-end test used the test's two iterations and two videos. These are different budgets and stochastic runs. The rows below illustrate what the harness records. They do not estimate a learning curve or confidence interval.

| Run | Contact slot F1 | Chamfer as reported | Force magnitude error | Curriculum vs static success | Computed gain |
|---|---:|---:|---:|---:|---:|
| Checked-in demo, 5 rounds | 1.000 | 68.51 mm | 17.9% | 100% vs 76% | +24 percentage points |
| Checked-in roadmap, 6 rounds | 1.000 | 13.08 mm | 9.1% | 98% vs 37% | +61 points |
| Fresh integration test, 2 rounds | 0.968 | 31.07 mm | 19.8% | 57% vs 36% | +21 points |

The demo's perfect F1 coexists with a reported spatial error roughly the cup's diameter. This is possible by construction. The roadmap's exact zero torque error merits the same scrutiny.

### What the metrics actually measure

| Finding | Replacement |
|---|---|
| [`eval/metrics.py:61–91`](src/tactile_spade/eval/metrics.py#L61) computes F1 on **slot occupancy**. Four slots are routinely synthesized. Chamfer uses at most the first 64 rows, skipping empty sets. Pressure transport uses the first 32 rows on a 1D pad index. With 16 environments and 16 timesteps per domain, both subsets come entirely from the first domain | Match contacts by object part and spatial tolerance or geodesic support, report F1 at multiple physical tolerances, topology event scores and area IoU. Score missing sets explicitly. Stratify across all domains, phases and forces |
| `math_utils.py:317–399` returns zero transport cost for either empty histogram. The debiased expression then clamps to zero. The returned cost omits the entropy term of the regularized objective. Torch Chamfer is a sum of squared distances across all predicted slots, while NumPy reports averaged unsquared distances | Separate contact presence, total load and shape. Specify physical ground costs and regularization. Test displaced, empty, permuted and scale-only predictions. Align training and evaluation units and masks |
| [`eval/benchmarks.py:74–131`](src/tactile_spade/eval/benchmarks.py#L74) sums all predicted forces without occupancy weighting and appends zero torque. Slotwise magnitude MAE uses active targets while its percentage denominator uses a different threshold and floor. The Markdown dashboard omits torque | Score masked vector forces after correspondence, separate normal/shear and low-load direction validity. Integrate moments at a common origin and test pure couples and off-axis loads. Report N and N·m, impulse, peak pressure and uncertainty |
| `eval/benchmarks.py:134–175` compares output changes on at most four clips with zero synthetic visual features and unchanged proprioception and pressure | Measure performance on real synchronized held-out episodes, raw renders and matched stylizations. Include absent, shifted and shuffled RGB and tactile inputs, vision-only, tactile-only and proprioception-only baselines |
| `eval/benchmarks.py:179–238` marks any success, injects a +z perturbation reduced to a magnitude, and counts any later success with small slip as recovery. Without induced slip it uses success as recovery | Require sustained terminal success without drop or violation. Apply calibrated disturbances of known direction. Report exposure, slip incidence, time to recovery, remaining displacement and conditional recovery with numerator and denominator. Report unavailable when no slip occurs |
| `eval/benchmarks.py:241–340` trains static DR on one fragile-pinch rollout with 90 updates. The adaptive agent receives multiple families, teacher interventions, replay, latent targets, visual input and 56 updates per iteration. `orchestrator.py:536–569` selects the best checkpoint on the nominal held-out benchmarks | Use the same task support, demonstrations, initialization, update and interaction budgets, replay, sensors, model selection and paired test draws. Keep an untouched final test. Report the single-task comparator separately as a weak baseline |

Randomness also needs ownership. The configured seed does not set all Torch sampling or Python's process-specific `hash()` used for prompt selection. Background completion order can affect visual sampling. Save seed streams, task lists, splits, sampled hypotheses, action histories, checkpoints, optimizer state, replay offsets, environment memory and model versions. Rerun from a snapshot and check episode-level results. The current CLI exports dashboards without a durable trained student checkpoint.

### Reassessing the roadmap

[`eval/benchmarks.py:343–396`](src/tactile_spade/eval/benchmarks.py#L343) can produce five green gates entirely from local proxies. Preserve separate statuses for *demonstrated*, *failed*, *unmeasured* and *invalid evidence*. A missing device, backend, cohort, denominator or reference should never produce a pass.

| Phase | Review disposition | Evidence required to advance |
|---|---|---|
| 0 — foundation | Calibration unverified, proxy performance only | Native target workload at ≥40k steps/s on declared hardware, valid contact mechanics, independent 50-grasp comparison, absolute calibration and sensitivity alongside the ≤8% shape target |
| 1 — ingestion | Replay validity failed, production scale unmeasured | No unsupported lift accepted in negative tests, supported positives retained, documented 1.5 cm / 10° pose gates plus force and effort closure, ≥35% yield from mined interactions, 1,000 raw hours/day and 25k distinct verified episodes |
| 2 — bridge | Pair integrity failed, real localization unmeasured | Complete timestamp joins, actual synthesis jobs and independent audits, ≥80% valid generation with false-accept bounds, ≥0.70 spatial contact F1 on held-out instrumented real objects |
| 3 — curriculum | Advantage unestablished | ≥75% valid independent screening, preregistered multi-round comparison with matched fixed DR and frozen tests. State whether +25 means percentage points or relative gain. Current code uses points |
| 4 — hardware | **Blocked** | Safe command failure behavior, independently validated controller, documented scale and rounds, then actual held-out hardware evidence for ≥80% success, ≤5% violations, ≤15% force and pressure error under predefined denominators |

These are interpretations of project targets and proposed acceptance criteria. They are not guarantees of safety. The existing tests are valuable for regressions in serialization, basic contact arithmetic, rejection heuristics, queueing and optimizer wiring. [`test_end_to_end.py`](tests/test_end_to_end.py) checks for files, populated fields and perfect synthetic admission. [`test_stage4_spade.py:101–109`](tests/test_stage4_spade.py#L101) permits unchanged success as an alternative to improved force error. [`test_v2_architecture.py`](tests/test_v2_architecture.py) checks export markers, synthetic perturbations and nominal filter interventions. Promote the counterexamples below to regression tests with independent expected physical outcomes.

<a id="priorities"></a>

## 12. Experiments that should determine investment

### First milestone — one instrumented lift with a meaningful failure

Start with one hand, one calibrated egocentric camera, a rigid instrumented cylinder, independent tracking, reference forces and measured actuator telemetry. Begin on a bench fixture with passive data acquisition. Defer powered policy trials until the hardware hold is resolved. Include approach, pinch, lift, hold, controlled slip, recovery, set-down and release. Vary ballast without changing appearance, surface friction without changing mass, and camera trajectory without changing object motion. Include a table-supported twin. This deliberately separates visual evidence, inertial demand and hidden grip force.

For every episode produce a synchronized plot of per-finger load and shear, contact locations, joint position and effort, object acceleration, external support, measured six-axis wrench and predicted wrench with uncertainty. Record where each series originated. The essential demonstration is that moving a contact patch changes the predicted moment correctly, increasing internal squeeze changes pressure at near-constant net wrench, and removing the grasp eliminates the lift. Publish failures alongside successes.

### Factorial comparisons with explicit rejection criteria

| Hypothesis | Matched comparison | Evidence that would change the decision |
|---|---|---|
| Video provides tactile information beyond geometry | Same geometry, SDF only vs image prior vs fusion vs time-shuffled images | A gain on held-out contact location and onset that survives identity and camera changes. If shuffled inputs tie, stop attributing the gain to video |
| Human contact priors improve embodiment transfer | Kinematic-only, patch-only, wrench-only, full transfer and permuted human fields on identical tasks | Lower independently measured pressure error and higher valid replay yield with no added overload. If motion and outcomes do not change, revisit the coupling |
| Appearance synthesis helps real transfer | Raw simulation, inexpensive photometric randomization, audited generated frames and real-only baseline at fixed physical trajectories | Improved performance on untouched real sequences and closed-loop tasks. If only the renderer audit improves, defer additional synthesis |
| Joint generation improves decisions | Temporal regression, action-only flow, flow with auxiliary heads, action-conditioned joint future model | Better calibrated multi-step torque, contact and moment forecasts **and** better recovery under unseen disturbances at matched latency |
| Adaptive design adds value | Uniform multi-family DR, stratified difficulty schedule, random designer, regret-only, full designer, and ablations without memory or tactile bonus | Higher area under held-out success versus simulation steps and wall time, without increased violation risk. If stratification ties, prefer it |
| The representation generalizes | Train on one morphology, evaluate on a second with mapped geometry, with and without a small calibration set | Demonstrate transfer on shared object-space outcomes. Separate zero-shot, calibrated and fully retrained results |

Preregister a primary endpoint of sustained completion without overload, drop or prohibited contact over a fixed task horizon. Record both conditional success among admitted episodes and success per raw attempt. Split before mining, grouping by subject, session, object instance and every derived variant. Reserve unseen geometry, materials, sensor units, cameras and a second embodiment as distinct stress tests. Select checkpoints on validation only. Use paired environment draws across methods, multiple independent training seeds, cluster-level uncertainty intervals by object and session, and a power calculation based on pilot variability. Report worst-group outcomes, sample efficiency, calibration and the failure tail alongside the mean.

For scale, zero violations in 20 independent trials still permits an exact one-sided 95% binomial upper bound of $1-0.05^{1/20}=13.9\%$. It takes at least 59 independent zero-event trials to bring that bound below 5% for one fixed population. Repeated frames, common seeds, related objects and reused checkpoints do not provide independent trials. This illustration is not a hardware qualification standard.

### Order of operations

| Priority and accountable discipline | Deliverable | Stop condition |
|---|---|---|
| **P0 · Controls and safety** | Disable unchecked dispatch. Implement solver-status policy, independent limits, watchdog and fault-injection tests across all QPs | Any invalid solution can reach an actuator interface |
| **P0 · Simulation and data** | Separate assisted labels, restore passive replay and physically coupled task motion. Repair parent and timestamp joins, persist executed actions and actual sensor streams | A displaced hand can lift, a reference change alters blind replay, or a training sample lacks a valid parent |
| **P0 · Infrastructure and evaluation** | Clean wheel with verified assets, resolved backend reports, reproducible snapshots, independent data splits and negative controls | A proxy can satisfy a physical gate, or a fresh checkout cannot reproduce the fixture |
| **P1 · Perception and mechanics** | Instrumented benchmark, trained priors, measured sensor response and coupled retargeting with uncertainty | Closure residuals exceed the preregistered measurement budget or the method cannot distinguish support from grip |
| **P1 · Learning** | Aligned temporal baseline, action-conditioned pressure, vertex and wrench forecasts, budget-matched curricula | The full method cannot outperform simple controls under independent evaluation |
| **P2 · Systems and transfer** | Scale the verified subset, then expand embodiments and task families one at a time with an independent validation set | Cost per useful sample rises without corresponding real generalization, or safety performance regresses |

**Investment conclusion.** Retain the kinematics, typed records, tactile integration kernel, bounded designer and test harness. Concentrate the next research cycle on falsifying the single-object experiment. A successful result would justify more visual synthesis and richer task design. Until then, a larger corpus, more simulation backends or a larger policy would make the existing errors harder to isolate.

<a id="probes"></a>

## Appendix | Reproduction and audit trail

Run from the repository root with the existing environment and local assets. The Allegro URDF used here has SHA-256 `6754896fef5a0e40f41dc2ebe9a8a16982645233ab3f2929506a9d742bf8d5fd`. The humanoid hash is `28a9c66d3089aaa0457c9b636c5958c03e6ccaeebd2d5312beaad8719f90907c`. The sandboxed integration diagnostic reported PyTorch 2.15.0+cu132 with CPU fallback. The suite used the default device selection. Its dashboard does not record the resolved device. The tests use temporary directories.

```bash
.venv/bin/python -m tactile_spade.cli check-integrations
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
  .venv/bin/python -m pytest -v -o faulthandler_timeout=120
```

The following standalone Python block reproduces the primary negative controls. Run it offline using the same thread settings. It instruments one verifier instance in memory, uses the unmodified implementation, reads the two checked-in Parquet stores and has no controller connection. The four category rows print category, unique RGB count, admission, fallback count, raw peak Pa and returned peak Pa. For the stored geometry cross-check in section 2, load each matching `robot_` + `h.episode_id` through `TactileZarrParquetStore.load_robot_episode` and repeat the same FK and gap calculation using that episode's own logged poses. Count frames with `gap.min(dim=1).values <= 0`.

```python
from dataclasses import replace
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from tactile_spade.config import load_config
from tactile_spade.stage1 import Stage1IngestionPipeline, generate_synthetic_egocentric_stream
from tactile_spade.stage2 import Stage2RetargetingPipeline
from tactile_spade.stage3 import Stage3CosmosPipeline
from tactile_spade.stage4 import FragilePinchEnv
from tactile_spade.stage4.anti_hacking import SystemIDObservabilityProbe
from tactile_spade.v2 import ControlBarrierSafetyShield, SafetyStateSnapshot

torch.manual_seed(42)
cfg = load_config()
cfg.device = "cpu"
s1 = Stage1IngestionPipeline(cfg)
s2 = Stage2RetargetingPipeline(cfg)
robot = s2.robot
raw = []
layer = s2.verifier.tactile_layer
original = layer.compute_tactile_step

def observe(**kw):
    result = original(**kw)
    raw.append(float(result.taxel_pressure_pa.max()))
    return result

layer.compute_tactile_step = observe
for i, cat in enumerate(("paper_cup", "bottle_cap", "rotary_knob", "box")):
    stream = generate_synthetic_egocentric_stream(
        video_id=f"ego_clip_{i:03d}", num_frames=36, object_category=cat,
        novel_object=bool(i % 2), seed=42+i)
    a = s1.ingest_streams([stream])[0][0]
    h, sdf = a.episode, a.asset.sdf
    raw.clear()
    b = s2.retarget_episode(h, sdf)
    # Four substeps per frame. Last candidate is the passing one in these runs.
    peaks = np.asarray(raw[-4*h.T:]).reshape(h.T, 4)
    print(cat, len(np.unique(stream.frames_rgb, axis=0)), b.gate.passed,
          (peaks[:, -1] < 5).sum(), peaks.max(), b.episode.taxel_pressure_pa.max())
    if i == 0:
        cup = b.episode
        x = b.sqp_result
        q = x.q.copy()
        q[:, 0] -= 0.5
        raw.clear()
        e, gate = s2.verifier.verify_replay(h, replace(x, q=q), sdf)
        pts = robot.forward_kinematics_torch(torch.tensor(e.q))[1]
        obj = torch.tensor(e.object_T_world)
        gap = sdf.sdf_and_grad_world_torch(pts, obj[:, :3, 3], obj[:, :3, :3])[0]
        print("separated", gate, float(gap.min()), max(raw), e.taxel_pressure_pa.max())
        zero = replace(h, hand_force_mag_rel=np.zeros_like(h.hand_force_mag_rel))
        z = s2.retarget_episode(zero, sdf).episode
        print("zero prior", abs(z.q-cup.q).max(),
              abs(z.taxel_pressure_pa-cup.taxel_pressure_pa).max())

s3 = Stage3CosmosPipeline(cfg, robot)
ctrl = s3.exporter.render_control_streams(cup, height=96, width=128, max_frames=12)
gray = np.where(ctrl.seg > 0, 20, 100).astype(np.uint8)
print("silhouette", s3.auditor.audit(np.repeat(gray[..., None], 3, axis=-1), ctrl))
s3.shutdown()

torch.manual_seed(42)
env = FragilePinchEnv(cfg, robot, num_envs=32, episode_len=20)
env.reset(torch.arange(32))
env.q[:, 0] -= 0.5
env.prev_taxel_pos = robot.forward_kinematics_torch(env.q)[1].clone()
act = torch.zeros(32, 22)
act[:, 2] = 0.75
act[:, 6:] = 0.7
for _ in range(3):
    _, hint, _, _, _, metrics = env.step(act, {})
    gap = env.object_sdf.sdf_and_grad_world_torch(
        env.prev_taxel_pos, env.obj_pos, env.obj_rot)[0]
    print("lift", float(gap.min()), int(metrics["task_succ"].sum()),
          int(hint.gt_tactile.contact_mask.sum()))
    act.zero_()
torch.manual_seed(42)
print(SystemIDObservabilityProbe().audit_env(env))

state = SafetyStateSnapshot(0., 14000., current_rcm_dev_m=0.0005,
                            max_rcm_dev_m=0.0005, current_zmp_x=0.13)
print("offline only", ControlBarrierSafetyShield().filter_action(np.zeros(4), state))
for run in ("demo_run", "roadmap_verification"):
    root = Path("data") / run / "store"
    ids = set(pq.read_table(root / "robot_manifest.parquet")["episode_id"].to_pylist())
    refs = pq.read_table(root / "cosmos_manifest.parquet")["source_robot_episode_id"]
    print(run, len(ids), len(refs), sum(ref not in ids for ref in refs.to_pylist()))
```
