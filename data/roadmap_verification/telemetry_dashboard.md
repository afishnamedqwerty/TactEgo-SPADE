# Tactile-SPADE Telemetry Dashboard (Section 8 & 9)

## KPI 1: Ingestion, Retargeting & Calibration Yield
- Stage 1 Pass Rate: `100.0%` | Mean Reproj Err: `0.90 px`
- Stage 2 Admission Rate: `100.0%` | Mean SQP Latency: `4.82 ms/frame` | Mean Pos Err: `1.04 cm`
- Phase 0 Calibration EMD: `0.0006` (Gate <= 0.08) | GPU Throughput: `84,443 steps/s`

## KPI 2: Tactile Estimation Fidelity (5 Held-Out Tactile Domains)
- Hand Pose: MPJPE `11.70 mm` | Joint Angle MAE `0.35 deg`
- Pressure Map: Pearson r `0.994` | EMD `0.0237` | Peak MAE `0.13 kPa`
- 3D Contact: F1 `1.000` | IoU `1.000` | Chamfer `13.08 mm`
- 3D Force & Wrench: Mag MAE `0.177 N` (`9.1%`) | Angle Err `3.61 deg` | Net Wrench Err `0.792 N`

## KPI 3: SPADE Curriculum Health & Closed-Loop Co-Evolution
| Iter | Compile % | Feas % | Obs Rej % | Regret | Diversity H | Student Loss | Bench Succ % | Bench Force MAE (N) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 100% | 100% | 0% | 0.371 | 2.09 | 0.483 | 0.0% | 0.058 |
| 2 | 100% | 100% | 0% | 0.806 | 2.14 | 0.214 | 36.2% | 0.046 |
| 3 | 100% | 100% | 0% | 0.560 | 2.30 | 0.245 | 61.3% | 0.037 |
| 4 | 100% | 100% | 0% | 0.064 | 2.34 | 0.202 | 61.3% | 0.031 |
| 5 | 100% | 100% | 0% | 0.145 | 2.35 | 0.168 | 80.0% | 0.029 |
| 6 | 100% | 100% | 0% | 0.263 | 2.34 | 0.188 | 98.8% | 0.026 |

## KPI 4: Visual-Tactile Alignment Health (Stage 3 Cosmos)
- Audit Pass Rate: `100.0%` | Mask IoU: `1.000` | Optical Flow: `1.000` | Cosmos-Reason2: `0.995`
- Sim-RGB vs. Cosmos-RGB Policy Gap: Action L1 `0.0021` | Force MAE Gap `0.0008 N`

## KPI 5: Physical Safety & Dexterity Metrics (External Shear Perturbation)
- Held-Out Task Success: `96.0%` | Fragility Overpressure Violations: `0.0%`
- Unplanned Slip/Drop Rate: `1.0%` | Micro-Slip Recovery Rate: `72.0%`

## SPADE vs. Static Domain Randomization (5 Held-Out Domains)
- Tactile-SPADE: `98.0%` vs. Static DR: `37.0%` (Gain: `+61.0%`)

## Section 8 Phased Engineering Roadmap Exit Gates
- [PASS] **Phase 0: Core Contracts & Sim Foundation** — sim >= 40,000 steps/s AND Drake Hydroelastic EMD <= 8%
- [PASS] **Phase 1: Stage 1 & 2 Ingestion + Retargeting Factory** — GPU replay admission rate >= 35% (<= 1.5 cm / 10 deg drift)
- [PASS] **Phase 2: Async Cosmos Visual-Tactile Bridge** — Cosmos audit pass >= 80% (IoU>=0.90, Reason>=0.85) AND Contact F1 >= 0.70
- [PASS] **Phase 3: Tactile-SPADE Closed-Loop MVP** — ED compile/physics/obs pass >= 75% AND >= +25% gain vs Static DR on 5 domains
- [PASS] **Phase 4: Scale-Out & Sim-to-Real Safety Readiness** — Success >= 80%, fragility violations <= 5%, online 3D force MAE <= 15%
