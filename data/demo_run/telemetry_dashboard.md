# Tactile-SPADE Telemetry Dashboard (Section 8 & 9)

## KPI 1: Ingestion, Retargeting & Calibration Yield
- Stage 1 Pass Rate: `100.0%` | Mean Reproj Err: `0.77 px`
- Stage 2 Admission Rate: `100.0%` | Mean SQP Latency: `5.69 ms/frame` | Mean Pos Err: `0.99 cm`
- Phase 0 Calibration EMD: `0.0006` (Gate <= 0.08) | GPU Throughput: `78,884 steps/s`

## KPI 2: Tactile Estimation Fidelity (5 Held-Out Tactile Domains)
- Hand Pose: MPJPE `15.43 mm` | Joint Angle MAE `0.74 deg`
- Pressure Map: Pearson r `0.985` | EMD `0.0450` | Peak MAE `0.28 kPa`
- 3D Contact: F1 `1.000` | IoU `1.000` | Chamfer `68.51 mm`
- 3D Force & Wrench: Mag MAE `0.454 N` (`17.9%`) | Angle Err `2.89 deg` | Net Wrench Err `1.108 N`

## KPI 3: SPADE Curriculum Health & Closed-Loop Co-Evolution
| Iter | Compile % | Feas % | Obs Rej % | Regret | Diversity H | Student Loss | Bench Succ % | Bench Force MAE (N) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 100% | 100% | 0% | 0.556 | 2.31 | 0.392 | 75.0% | 0.055 |
| 2 | 100% | 100% | 0% | 0.310 | 2.17 | 0.156 | 40.0% | 0.045 |
| 3 | 100% | 100% | 0% | 0.212 | 2.27 | 0.110 | 80.0% | 0.041 |
| 4 | 100% | 100% | 0% | 0.233 | 2.29 | 0.140 | 100.0% | 0.038 |
| 5 | 100% | 100% | 0% | 0.437 | 2.29 | 0.110 | 100.0% | 0.050 |

## KPI 4: Visual-Tactile Alignment Health (Stage 3 Cosmos)
- Audit Pass Rate: `100.0%` | Mask IoU: `1.000` | Optical Flow: `1.000` | Cosmos-Reason2: `0.993`
- Sim-RGB vs. Cosmos-RGB Policy Gap: Action L1 `0.0017` | Force MAE Gap `0.0021 N`

## KPI 5: Physical Safety & Dexterity Metrics (External Shear Perturbation)
- Held-Out Task Success: `100.0%` | Fragility Overpressure Violations: `0.0%`
- Unplanned Slip/Drop Rate: `0.0%` | Micro-Slip Recovery Rate: `100.0%`

## SPADE vs. Static Domain Randomization (5 Held-Out Domains)
- Tactile-SPADE: `100.0%` vs. Static DR: `76.0%` (Gain: `+24.0%`)

## Section 8 Phased Engineering Roadmap Exit Gates
- [PASS] **Phase 0: Core Contracts & Sim Foundation** — sim >= 40,000 steps/s AND Drake Hydroelastic EMD <= 8%
- [PASS] **Phase 1: Stage 1 & 2 Ingestion + Retargeting Factory** — GPU replay admission rate >= 35% (<= 1.5 cm / 10 deg drift)
- [PASS] **Phase 2: Async Cosmos Visual-Tactile Bridge** — Cosmos audit pass >= 80% (IoU>=0.90, Reason>=0.85) AND Contact F1 >= 0.70
- [PENDING] **Phase 3: Tactile-SPADE Closed-Loop MVP** — ED compile/physics/obs pass >= 75% AND >= +25% gain vs Static DR on 5 domains
- [PENDING] **Phase 4: Scale-Out & Sim-to-Real Safety Readiness** — Success >= 80%, fragility violations <= 5%, online 3D force MAE <= 15%
