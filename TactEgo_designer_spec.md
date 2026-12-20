# TactEgo-SPADE | Designing tasks from contact failures

**Architecture decision and experiment specification · 18 December 2026**

**Implementation update, 19 December 2026.** The [paired feedback runbook](HYBRID_DESIGN.md) and [experimental review](thesis_review.md#paired-feedback-redesign) describe the subsequent native hand implementation and its evidence limits. The original design below records the broader target.

## 1. The decision

Build a conditional egocentric world–action model for one fixed instrumented hand. Give it a second use as a fast predictor of **which physical situations will expose a skill deficiency**. Train a separate task designer to search over scenes and event sequences. A trusted compiler creates the executable RL environment, a physics backend realizes the interaction, and an evaluator outside the designer computes success. This separation lets the team replace the predictor without invalidating the benchmark.

The first product is a repeatable loop that discovers one previously unseen failure, generates related tasks that isolate its cause, trains a policy and shows improvement on fresh physical variations. Track **newly mastered contact behaviors per unit of training cost** alongside performance on a fixed deployment distribution. Count visually distinct variants of the same trajectory once for physical coverage.

**Scope.** This is a proposed architecture, informed by the six named studies, SPADE, current simulator documentation and the earlier thesis review. The cited works establish components separately. No source establishes the performance of this combination. No target URDF, sensor characterization, robot logs or simulator runtime were supplied. The companion script demonstrates an inverse-design calculation on a hypothetical two-pad model. It does not run a simulator or train a policy.

### What exactly comes from each paper?

| Source | Specific design choice | Boundary of the borrowed claim |
|---|---|---|
| [Ego2X](https://arxiv.org/abs/2611.24138) | Index human contact by object surface, interaction phase, grasp mode and relative importance | Object anchors can transfer even if human and robot fingers differ. Absolute traction remains uncertain |
| [ImPress](https://arxiv.org/html/2612.22931v1) | Include object–object contact. Bias a sampling controller's proposal distribution toward human-loaded regions | A region is a prior for search. Preserving every pressure value can prevent a feasible alternative grip |
| [ReForce](https://arxiv.org/abs/2608.15560) | Add a residual controller to a geometric retargeting reference. Compare contact tracking with the residual disabled | Force targets require provenance and uncertainty. A controller cannot turn unobserved shear into ground truth |
| [DexTacWAM](https://arxiv.org/pdf/2609.24976) | Retain per-finger spatial features, pose-aware compression, tactile prediction and an action expert | Compare with touch only as input. Test whether compression discards onset, edge slip and peak pressure |
| [Contact-WAM](https://arxiv.org/pdf/2612.01086) | Give tactile prediction dedicated capacity alongside future geometry, appearance and action | A joint generator still needs evaluation with actions fixed externally |
| [FAWAM](https://arxiv.org/abs/2606.08555) | Use force/torque history, predicted load and feedback residuals | End-effector wrench and the wrench exerted on an object are different measurements |
| [SPADE, sections 4–5](https://arxiv.org/pdf/2608.19197) | Corpus grounding, memory, adaptive proposal policy, matched play with and without hints, difficulty targeting | Preserve an independent physical verifier and fixed safety limits. A hint can reveal irreducibly hidden physics |

[GenDexHand](https://arxiv.org/abs/2511.01791) already explores generative dexterous simulation with placement and scale refinement. A useful research distinction is to select tasks by **what reaction, contact transition or failure they elicit**, then measure whether training fixes that weakness across objects.

## 2. Four interfaces and three feedback loops

| Interface | Inputs available at call time | Outputs | Update source |
|---|---|---|---|
| Actor π | Available ego images, measured touch and proprioception, past commands, goal, embodiment | Distribution over references acceptable to the actual controller | Demonstrations, then RL on independently scored executions |
| Predictor F | Actor history plus a specified candidate reference sequence | Joint samples of realized motion, effort, contacts, tactile streams, object motion, wrench and outcome | Time-aligned, unassisted executions including failures |
| Designer D | Training archive, skill estimates, failure records, asset catalog, hand capabilities and frozen model versions | Typed task program, physical parameters, optional hint and expected distinguishing event | Paired difficulty estimates and subsequent held-out learning progress |
| Compiler and evaluator | Signed asset/configuration versions, task program, backend capabilities, trusted measurements | Executable reset/step behavior, event traces, independent task scores and reasons for rejection | Engineering validation and versioned test fixtures |

**Fast feedback** uses the latest proprioception and touch to correct a short command prefix. The world model should never have exclusive control of a latency-critical response. **Training feedback** updates the actor and predictor on physical rollouts at different cadences. **Curriculum feedback** snapshots the learner, proposes a batch, compares performance under paired variations and allocates future training. Keep the world model frozen while scoring a given batch. Otherwise model changes can masquerade as student progress.

A shared video backbone is a reasonable experiment. Keep logically separate actor, dynamics and designer calls with different access to privileged data. In particular, a designer may know the true material parameters. The deployed actor must infer them only through available observations. The simulator must never read the predictor's future contact field as an applied load.

## 3. The fixed hand is an engineering contract

Create an immutable embodiment bundle E. The initial application can cache the same features for every episode. A universal multi-hand encoder should wait until a second hand justifies it.

| Bundle | Contents and conformance test |
|---|---|
| Mechanism | URDF, referenced meshes, units, fixed transforms, inertial frames, contact geometry, collision groups and wrist/arm boundary. Verify joint and link order, FK, Jacobians, gravity and collision positions after every import |
| Drives | Actuator order, motor-to-joint map, coupling, gear ratio, deadband, limits, speed-dependent torque, mode, gains, latency and saturation. Replay measured unloaded and loaded responses |
| Skin | Per-taxel link, local surface pose and footprint, valid directions, area, raw units, gain, saturation, noise, crosstalk, temperature, delay, hysteresis and dead channels. Verify loading, unloading and slip on unseen locations |
| Assets | Separate visual and collision geometry plus a common reference surface, link/part IDs, material data, mass, center of mass, inertia, permitted joints and uncertainty. Track mesh remapping errors |
| Sensing | Intrinsics, lens, extrinsics, camera motion, observation time, arrival time, clock transforms, force/torque calibration and available modalities. Test a moving camera over a fixed target |
| Operating envelope | Allowed skills, reachable reset set, available action modes and independently approved limits. Keep these outside designer control |

The URDF alone cannot specify measured torque or sensor response. A position-controlled hand receives position targets with the supported gains or feedforward. Predicted motor current, shaft torque, generalized joint effort and realized position are distinct channels. An unactuated floating wrist cannot provide arbitrary object support.

### Data representation

Define one ledger per executed interaction. Use native clock times and retain reset ID, environment slot, episode, source, variant, asset, calibration, backend, policy and checkpoint IDs. The physical transition owns the visual derivative. Never draw an unrelated image for the transition.

| Tensor or record | Illustrative shape | Meaning |
|---|---|---|
| Accepted reference and realized state | H × nᵤ, (H+1) × n_q, (H+1) × n_v | Distinguish proposed, filtered and actually accepted reference, servo input and state history |
| Actuator telemetry | Tₐ × nₐ × channels | Current, effort estimate, measured effort where available, validity, saturation and power |
| Native sensor observation | Tₛ × N_taxel × C | Raw sensor channels and timestamps, with independent calibration and availability masks |
| Interface traction | Tₚ × K(t) × 3 | Physical pressure p and signed tangent tractions s₁, s₂ in Pa on supported patches, plus area and tangent basis |
| Contact graph | Ragged edges indexed by time | Hand link and object part triangles, barycentric anchors, patch lineage, mode, probability, gap, relative motion, confidence and source |
| Per-vertex output | Tᵥ × (V_hand + V_object) × channels | Occupancy, normal pressure, signed shear, slip and validity on versioned surfaces. Distinguish unknown from unloaded |
| Object wrench | Tₚ × N_parts × 6 | Hand-on-object resultant in N and N·m at a declared origin, plus separate tool, fixture, gravity and support terms |
| Ego observation | T_camera × view × latent | Calibrated exposures aligned to physical states, edge visibility and optional appearance variant |

H counts command intervals. Each other time axis follows its stream. A starting window of 16 commands at 30 Hz spans 0.533 s and contains 128 samples if touch genuinely runs at 240 Hz. Use measured rates and test prediction at onset, peak, slip, release and endpoint. Interpolation cannot recover missing impulses.

A set of per-vertex logits does not encode two-surface topology. Store **which patch touches which**, when it appears and disappears, and how it moves across material coordinates. A rolling contact can change material points without local slip. Include object–environment edges so that a table reaction is never mistaken for hand support.

## 4. Make force, topology and wrench predictions mutually testable

For each patch element on the object with inward normal n, tangent basis T, quadrature area A and position x, use

$$
f_i=A_i(p_i n_i + T_i s_i),\qquad p_i\geq0,\qquad \|s_i\|\leq\mu_i p_i.
$$

$$
W_H(o)=\left[\sum_i f_i,\quad\sum_i (x_i-o)\times f_i+\sum_i m_i^{\rm residual}\right].
$$

Use additional moments only for unresolved patch couples. If the solver returns point forces in N, do not multiply by area. If it returns impulses, retain the integration interval and sum impulses before dividing by elapsed time. When rasterizing onto vertices, conserve patch force and first moment or log the residual. A pressure visualization produced from sparse point forces is one reconstruction among many.

For a free rigid object at the center of mass, check the translational and angular impulse of **all** external loads against state change in a common inertial frame. Separate support and other objects. For an articulated part include its parent joint reaction, friction and permitted motion. Enforce equal and opposite hand reaction and compare the resulting generalized load against the actuator model. A stationary pinch can carry substantial internal squeeze with no net moment. A pure couple can have zero resultant force.

**Sensor generation.** Predict physical interaction first. A sensor decoder maps local history, temperature, spatial footprint and delay to measurable taxel channels. For a normal-only skin, shear estimates are latent hypotheses. Label them accordingly and validate on a separate shear fixture. Compare integrated force, moment and pressure-center motion as well as per-taxel values. Model tangential memory across contact and clear it on release. [HydroShear](https://arxiv.org/abs/2603.00446) motivates path-dependent shear, and [Beyond Binary](https://arxiv.org/abs/2605.28812) provides a useful center-of-pressure baseline.

**Independent measurement.** Use a fixture with several known off-axis loads, tracked geometry, registered pressure measurements and calibrated multi-axis force/torque sensing. Vary preload, speed, friction, dwell and unloading separately. Use held-out materials, pad replacements and drive conditions. Check the object's free-motion balance and table-supported twin. A wrist cell includes distal dynamics, gravity and other contacts. Instrument or bound those effects before mapping the reading to the object. If only resultant force is measured, no per-vertex accuracy claim follows.

## 5. Simulator integration without counting the same engine twice

| Path | Proposed role | Required audit |
|---|---|---|
| [Newton hydroelastic contact](https://newton-physics.github.io/newton/stable/concepts/hydroelastic.html) | Candidate high-throughput contact and compliant-pad implementation | Record solver, collision pipeline, SDF resolution, material parameters, reduction, damping, timestep, capacity overflows and observed convergence. For [SolverMuJoCo with Newton contacts](https://newton-physics.github.io/newton/latest/solvers/mujoco.html), configure the relevant Newton contact path explicitly |
| [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/physics/newton_physics.html) and [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/concepts/sensors/contact_sensor.html) | USD scene composition, calibrated ego rendering, vectorized RL management, optional PhysX comparison | Identify active physics backend. Check whether reported forces include friction and isolate each collision partner. Aggregate body force is insufficient for local pressure |
| [Native MuJoCo](https://mujoco.readthedocs.io/en/latest/programming/simulation.html) | Compact deterministic regression scenes, action branching and contact-model sensitivity | Read active contact forces using `mj_contactForce`. Transform from contact basis, test sign and accumulate moment arms. A contact without intrinsic torque may still generate object torque |
| Instrumented physical fixture | Calibration and out-of-model evaluation | Resolve offsets, dynamics and sensor uncertainty independently. Reserve unseen traces for final validation |

Two API details matter. [Newton SensorTactile](https://newton-physics.github.io/newton/latest/api/_generated/newton.sensors.SensorTactile.html) reports local normal deformation in metres, and selects the largest deformation when contacts overlap a taxel. [MuJoCo's tactile sensor](https://mujoco.readthedocs.io/en/latest/XMLreference.html#sensor-tactile) reports depth and, with suitable mesh normals, magnitudes of tangential sliding speeds. Neither output directly supplies calibrated pressure and signed shear. Pin installed versions and run feature probes before using these APIs.

**Single authority per rollout.** Step one solver. Export the resulting poses, contact ledger and sensor history. Render those exact poses without stepping a second independent dynamics world for labels. Cross-backend tests start from matched initial data and replay the same time-indexed commands in separate rollouts. A Newton run using MuJoCo Warp and an Isaac Sim run using Newton can share a solver. Treat their agreement as implementation evidence only. Compare a genuinely different contact formulation and real traces.

Before scaling, run a free fall, single calibrated touch, horizontal slide, sticking hold, release, unsupported attempted lift, pure couple, off-center load and a sustained viable grasp. Require finite fields, verified units and time bases, no unknown support, bounded force and moment residuals, sensitivity to changed commands and stable results under refinement. Publish the validated regime by task, contact type and range.

## 6. Train the predictor to answer interventions

Start with a compact temporal actor and predictor. Then initialize a video backbone from a documented [Cosmos Policy](https://arxiv.org/html/2601.16163v1)–style checkpoint and compare at matched data and cost. Its published formulation uses observations at the current time and at the chunk endpoint. The proposed model adds causal history and within-chunk tactile and mechanical trajectories. A denoising model that generates an impressive successful grasp can still be useless at predicting a rejected action.

**Training sequence**

1. Mine human clips with calibrated camera motion and object identity. Use [EgoPressure](https://yiming-zhao.github.io/EgoPressure/) for hand UV supervision and [EgoPHI](https://static.siplab.org/papers/eccv2026-egophi.pdf) for uncertain geometry-conditioned, normal-force priors. Keep occluded surfaces, scale and unknown support uncertain. Map reliable patches onto moving object links. Keep true human measurements separate from synthetic and inferred fields.
2. Generate several robot references per clip. Use kinematic retargeting, object anchors, contact-biased trajectory sampling and a bounded force residual. Optimize over realizable arm and hand motion, effort, joint rates and contact modes. Verify by unassisted command replay. Keep physically valid failures alongside successes. Never move the object toward the reference during verification.
3. Train per-pad spatial encoders and load/event decoders on calibrated data. Use missingness masks, native timestamps, saturation indicators and frame transforms. Compare dense touch with binary contact, pad totals and center-of-pressure features. If the sparse representation wins at deployment, retain the dense field as supervision and an audit output.
4. Fit the actor on valid demonstrations. Fit a separate conditional forecast on all valid executions. With shared weights, change conditioning masks so the model can sample actions, clamp a supplied action sequence or forecast risk. Teacher commands label imitation. Actual accepted commands and controller behavior label physical transitions.
5. Branch from the same full simulator state, including drive state, friction history, sensor lag and hidden properties. Change one allowed command or disturbance at a time. Repeat under matched hidden-world samples. Score signs and sizes of changes in contact, slip, torque, wrench and outcome. An expert may squeeze hardest on the hardest objects. Its observational logs alone can reverse the inferred effect of squeezing.
6. Train a lightweight actor with vectorized RL using the trusted task reward, independent constraints and optional privileged critic. A practical first comparison is a bounded residual trained with PPO over a frozen imitation controller versus a directly trained actor with identical observations. Record the likelihood of the actual sampled policy action. Never pretend clipped or mixed teacher commands were sampled from that distribution. Periodically distill successful behavior and refit F on the newer policy's successes and failures.
7. Use the large model for offline proposal search and, if justified, slower receding-horizon planning. Run the fast controller on fresh sensor inputs. Compare direct policy, model ranking and feedback alone. Keep only the components that improve held-out outcomes under the same runtime deadline.

For a fixed candidate command U and observation history h, forecast a joint sample of latent contact state, body and actuator state, sensor response and ego video. Integrate traction into wrench with the known operator. Compare with an independently supervised wrench decoder or physical reading. Avoid counting a wrench calculated from the same pressure labels as extra independent evidence.

Use a discrete transition loss for contact birth, split, merge, slide, stick and release, conditional load likelihood, area-weighted field loss, rotation-aware state loss, force and moment residuals with separate units, sensor prediction and calibrated event probabilities. Mask unavailable labels and normalize by valid support. Evaluate probability calibration by phase and report coverage, sharpness, onset timing, peak and impulse. Score selected outcomes without access to future truth.

## 7. Convert model predictions to executable tasks

### Search in the direction opposite to forward prediction

Let z be a task program, ξ a reset and disturbance draw, and b a descriptor derived from a realized trajectory. Examples of b include a load transfer between fingers, a signed moment reversal, an incipient slip followed by regrasp, or a short interval during which a fixture supports the tool. The archive stores where the learner fails in b-space. It also records successful alternatives since multiple strategies may be valid.

1. Choose an underdeveloped behavior and a validated parent from the archive. Retrieve similar human and robot interactions by object part, contact graph transition and failure class.
2. D proposes **causes** z that might elicit the target event. Examples include shifting ballast, changing a latch, adding clearance variation, changing the reachable grasp surface or changing the direction of a disturbance. Maintain geometry, mass, inertia and friction correlations.
3. Build a plausible initial observation history for each candidate using a render, reset or short physical probe. A video predictor has no automatic access to a proposed hidden mass. Either use a separate training-only forecast conditioned on explicit scene parameters, marginalize its hidden-state belief, or pay for simulator steps. Do not smuggle latent parameters into the deployed actor.
4. Roll out the frozen actor with F for short horizons or run a cheaper learned surrogate of the descriptor distribution. Rank by probability of the desired event, expected skill improvement, measured uncertainty, diversity and cost. Exploration must include a random subset of low-ranked candidates so a bad surrogate cannot permanently hide useful tasks.
5. Compile survivors and run actual physics. Verify task reachability, observation availability, consistent contacts and independent success. Store the measured descriptor even if it contradicts the predicted one. Update the model from the discrepancy.
6. Promote only after matched evaluation. Do not reward the student for matching a canonical contact trace when a different valid strategy solves the task. If a specific skill is essential, design the scene so a real physical requirement demands it, then test shortcuts.

### Task program

A program identifies entities and parts, initial-state distributions, permitted interactions, time or event-triggered disturbances, an ordered or branching graph of subgoals, task predicates and an optional hint. A versioned compiler supplies allowed actions, observation schema, constraints, reset, step, termination, reward shaping, evaluation and logging. The designer selects from vetted primitives and cannot change integration rules or telemetry.

Example proposal, with illustrative SI parameters and references to components that must be implemented by the target system:

```yaml
schema: contact_task_v1
embodiment: fixed_hand_v1
parent: supported_lift_v1
assets: [split_cylinder_v1, instrumented_support_v1]
physical_variant:
  mass_kg: 0.120
  com_x_m: 0.00853
  contact_friction: 0.50
  inertia_rule: recompute_from_realizable_ballast
reset: object_on_support_hand_clear
goals:
  - {event: lift_clear, reference: support, min_height_m: 0.04}
  - {event: maintain_pose, duration_s: 1.0, limits: pose_budget_v1}
  - {event: place_and_release, region: destination_v1}
diagnostic_target: asymmetric_load_after_support_loss
paired_control: centered_ballast_same_mass
hint: attend_to_differential_pad_loading
observation_profile: causal_ego_proprio_touch_v1
constraint_profile: locked_hand_envelope_v1
evaluator: independent_lift_hold_place_v1
```

Validate that the mass distribution can be manufactured or simulated consistently, the destination is reachable, the object begins supported and the goal starts unsatisfied. Emit a reset seed, scene hash, engine version, reference-frame map, collision pairs and terminal failure categories. Reject a physically unsupported requested feature at compile time. Compilation alone gives no feasibility credit.

### Breadth comes from changing interaction structure

| Capability | Designer can vary | Event to expose | Independent completion test |
|---|---|---|---|
| Fragile power grasp | Load, friction, available patch area | Slip margin versus pressure cap | Unsupported hold followed by intended release without overload |
| Precision pinch | Edge width, tilt, support clearance | Contact localization and asymmetric loading | Extract single target without moving neighbor |
| In-hand reorientation | Shape, center of mass, goal rotation | Roll, finger gait and contact reassignment | Target orientation with symmetry accounted for and stable retention |
| Disturbance recovery | Impulse direction, timing, sensor delay | Incipient slip, force redistribution | Report recovery conditional on induced slip, plus overall retention |
| Torque and articulation | Detent, hinge friction, thread lead | Signed moment reversal, axial preload | Correct joint motion and final state without lifting the fixture |
| Insertion and alignment | Clearance, chamfer, fixture pose | Rim contact, search, jamming | Full depth and alignment under lateral load limits |
| Tool use | Lever length, moving pivot, object resistance | Hand–tool and tool–target wrench transmission | Target displacement under approved loads, independently of handle motion |
| Surface following | Curvature, drag, target force band | Moving pressure center and shear | Coverage plus force-band dwell and no prohibited contact |
| Occluded manipulation | Camera occlusion, contact accessibility | Tactile disambiguation and safe exploration | Correct choice under matched visual ambiguity |
| Sequential manipulation | Compose extract, rotate, insert and release | Contact transition across skill boundaries | Each observed postcondition plus final assembly |
| Deformable handling, later | Material and support configuration | Distributed deformation and grip | Verified shape and damage criterion with two-way mechanics |
| Bimanual handover, later | Receiving grasp and transfer timing | Shared support and load migration | Stable transfer with no external support. Requires a second controlled hand |

An articulated task needs joint semantics. A deformable task needs a material model. A fixed hand without an actuated arm may only support a subset of this table. Gate families by the actual system. New object colors are appearance augmentation. New contact roles, goals and physical transitions constitute a stronger form of curriculum expansion.

## 8. Adapt SPADE without rewarding the wrong behavior

The published [SPADE algorithm](https://arxiv.org/pdf/2608.19197) uses a shared model in designer and agent roles. Its reported deployment combines floored, normalized hint regret with weight 0.4 and a difficulty term with weight 0.6 that is flat from 40% to 60% success. It delays the designer update and handles off-policy sampling. Implement this as a reference comparison. Those coefficients are not established robotics defaults.

**Use the same student twice.** Freeze policy weights and evaluate matched resets and disturbances with and without a permitted hint. A hint might name a stabilizing contact region or suggest probing before twisting. Also test an irrelevant hint and genuine hint dropout. The privileged feasibility controller is separate. It can establish a viable strategy, but its score difference from the student mixes competence with privileged information.

For externally adjudicated binary success J, store signed paired regret

$$
\widehat{\Delta}_{hint}(z)=\frac{1}{n}\sum_{i=1}^{n}\left[J_i^{hint}(z)-J_i^{blind}(z)\right].
$$

Report counts helped and harmed, paired uncertainty and blind success. Do not erase harmful hints in storage. Treat a scene as learnable when the information needed for the better action is available before the decision or a robust common strategy exists. A hidden material ID that only the hint reveals can make an impossible discrimination look maximally educational.

**Pay for subsequent learning.** For a small sample of proposals fork the same learner, train one copy on a candidate batch and the other on a matched reference batch. Estimate the paired difference on fresh **development** tasks. Track improvement on related tasks and forgetting across previous domains. Fit an inexpensive acquisition model to predict this delayed gain per unit of measured cost. Keep an exploration quota and a minimum rehearsal quota. Use stratified sampling and a contextual bandit before training a large designer with RL.

| Observation | Destination |
|---|---|
| Physical rule violated, invalid join, unsupported backend or ghost contact | Quarantine for engineering regression. No policy or designer reward |
| Valid physical failure, high predictor error | Dynamics or sensor calibration queue. Retain the failed rollout |
| Valid, feasible and solvable with deployable information, student fails | Skill curriculum, with a matched easier parent |
| High hint gap, indistinguishable observations, incompatible required actions | Sensing, robust-policy or task-redesign queue |
| Stable success and accurate forecast | Rehearsal archive, generate a composition or changed physical regime |
| Candidate does not achieve the intended event | Use the realized event for indexing and update proposal calibration |
| No feasibility witness found | Unresolved search case. Absence of a witness is not proof of impossibility |

A practical batch might reserve 50% of simulator time for currently learnable failures, 20% for broad random exploration, 20% for rehearsal and 10% for disagreement investigation. These are proposed starting budgets. Keep defective episodes out of actor training. Compare with equal-budget uniform sampling. Archive the probability of selection, sampling version and all rejections. When updates are delayed, retain the behavior policy likelihood or refit from fresh on-policy batches.

### One iteration

```text
freeze actor, predictor, proposal sampler and evaluation versions
sample one capability and retrieve a physical parent plus a matched control
propose changed assets, parameters or subgoal transitions
run schema, hand-capability and analytic reachability screens
predict event distributions and rank proposals with an exploration reserve
compile, reset and validate selected scenes on a declared physics backend
seek an independent feasible trajectory and execute positive and negative controls
pair hinted and blind actor rollouts under common exogenous scenario draws
score independently, estimate signed gaps and route evidence by failure cause
train the actor on eligible tasks and predictor on valid physical transitions
evaluate fixed development tasks and occasional matched learner forks
update designer from realized events, learnability, progress, forgetting and cost
checkpoint archive, learner, random streams, provenance and promotion decisions
```

The outer loop can run continuously with immutable snapshots and bounded queues. Pause automatic promotion when calibration drifts, a verifier invariant fails, pending labels grow stale or protected validation performance regresses. Keep a last accepted checkpoint. Hold out a separate final test distribution that neither the designer nor checkpoint selector sees.

## 9. Worked example and executable companion

The companion `contact_task_designer.py` demonstrates **inverse scene design** for the steady hold phase. It asks which parameter changes produce a chosen fraction of ideal grip capacity. It also includes a helper for paired hint outcomes. It does not connect to a hand, generate mesh assets, run a learned policy or implement multi-domain simulation.

Assume two opposed horizontal point contacts at x = ±r with equal inward normal loads, no other support, vertical shear only and no patch couple. Let the object's center of mass be offset by d along x. Gravity acts along −z. An external couple about +y is M. Each pad has uniform loaded area A and an independent normal-force bound. Let $N_{max}=\min(Ap_{max},N_{act})$. Force and moment equilibrium about the midpoint give

$$
t_L=\frac{mg-(mgd+M)/r}{2},\qquad
t_R=\frac{mg+(mgd+M)/r}{2},\qquad
\rho=\frac{\max(|t_L|,|t_R|)}{\mu N_{max}}.
$$

For the illustrative parent, r = 30 mm, A = 120 mm² per side, pressure limit = 14 kPa, actuator limit = 2 N per side, μ = 0.5 and mass = 120 g. Capacity is 1.68 N per side. A centered hold needs 1.1772 N per side, or 70.07% of capacity. Requesting 90% gives six scenes across four mechanisms.

| Mutation, all else fixed | Values generated | What a policy must handle |
|---|---:|---|
| Centered mass | 154.13 g | More vertical force with balanced loads |
| Surface friction | 0.3893 | Same wrench with less slip margin |
| Lateral center-of-mass offset | ±8.53 mm | Differential shear and opposite signed moments |
| External y couple | ±0.010044 N·m | Same static demand as corresponding offset, different causal origin |

All six need the same ideal minimum normal force, 1.512 N per pad. The offset and external couple pairs have identical static wrench requirements about the chosen origin. No model can distinguish their cause from that single load snapshot. A change in object orientation relative to gravity or a separately timed external disturbance can distinguish them when the task permits it. They are especially useful for testing whether a policy learns the observable response, or exploits a simulation identifier.

At a 15 mm offset the ideal required capacity exceeds 100%. This is a negative control for the stated two-contact mode. A hand allowed to regrasp or change pose may solve the broader task. The code tests equilibrium and emits candidate records with a private diagnostic. Never expose the diagnostic to the blind actor. Nominal area can overestimate real contact and an average pressure cap cannot establish peak safety.

```bash
python contact_task_designer.py --test
python contact_task_designer.py --target 0.90 --seed 7
```

Python 3.10 or newer, standard library only. The second invocation prints JSON. The target is a fraction of static grip capacity, not a probability of success. Nine tests passed during preparation covering centered load, mirrored moments, overload, inversion and equilibrium, invalid physics inputs, impossible target direction, paired outcomes, missing evidence and reproducibility.

## 10. What would justify continuous scaling?

**First comparison.** Run the same hand, observation contract, base policy, verified simulator and training budget on three families that expose different requirements. Use support withdrawal with eccentric ballast, signed rotation against a detent, and alignment under occlusion. Each family needs its own physical feasibility witness and independent completion predicate. If the rig cannot translate or rotate as required, replace the unsupported task with one inside its measured workspace.

| Hypothesis | Matched arms | Decision metric |
|---|---|---|
| Touch contributes beyond geometry | Vision and proprioception, binary contact, pressure center and totals, full field, time-shuffled field | Safe sustained completion and response to perturbation |
| Joint contact forecasting improves control | Reactive feedback, touch-conditioned actor, auxiliary prediction, action-clamped forecasting with planning | Paired action-effect accuracy, recovery and tail loads at equal latency |
| Human priors improve exploration | Geometry-only, shuffled prior, relative-contact prior, instrumented oracle | Independently viable rollouts per raw input hour and time to first usable policy |
| Learned model improves environment search | Identical proposal stream with random selection, analytic ranking or learned ranking | Realized target events per simulator hour, missed opportunities in random audits and final actor gain |
| Adaptive design improves broad capability | Uniform matched support, stratified curriculum, frozen replay of discovered tasks, SPADE-style score, measured-progress designer | Area under held-out performance versus interactions and versus cost, worst-family success and forgetting |
| Video pretraining pays for itself | Small temporal model, frozen video features, adapted video checkpoint | Improvement per accelerator-hour and per measured robot episode |

Define **mastery** per family before looking at test outcomes. Require a lower confidence bound on sustained success, an upper bound on adverse events and a retention test after later training. Determine thresholds from the application and hazard review. Maintain separate evaluations for new physical parameters, new object instances, new contact sequences and new compositions. Split by source, object and session before deriving variants. Pair methods by scenario, use multiple learner seeds and cluster uncertainty by physical instance and session.

**Stop rules.** If analytic ranking ties learned ranking, keep the analytic screen. If full fields tie a pressure-center baseline, avoid paying for dense online decoding. If a frozen task archive matches continuous redesign, the archive may be the useful product. If models agree with each other but disagree with measured loads, recalibrate before training further on those regimes.

The previously reported infeasible command output and assisted contact replay remain independent blockers for powered deployment and training-data promotion. This proposal assumes offline work until they are resolved. Automated task generation carries no authority to send commands to hardware.

