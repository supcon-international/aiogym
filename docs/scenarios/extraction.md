# Multistage extraction model

`scenario = "extraction"` · [User guide](../user-guide.md)

## Physical interface

Five-stage counter-current liquid-gas column, adapted from [PC-Gym](https://github.com/MaximilianB2/pc-gym).

| Interface | Ordered values / units |
|---|---|
| State | 10 concentrations, alternating liquid/gas for stages 1–5 |
| Output | `stage_5_liquid_concentration` (`CX5`) |
| Action | `[liquid_feed_flow, gas_feed_flow]` in `[0, 1]` |
| Physical flow ranges | Liquid `5–500 volume/h`; gas `10–1000 volume/h` |
| Observation | 11 normalized values: 10 states and `CX5` reference |
| Disturbances | `liquid_feed_concentration`, `gas_feed_concentration`, `mass_transfer_coefficient`; hidden from policy |
| Timing | Control `0.1 h` (6 min) |

Both action channels are required. Time is in simulated hours derived from the
equations, not a calibrated real-column response time.

## Default task

| Setting | Value |
|---|---|
| Initial output | Equilibrium at `CX5=0.30` |
| Initial normalized action | `(0.320519, 0.5)` |
| Initial physical flows | `(163.657, 505) volume/h` |
| Target from reset | `CX5=0.40` |
| Horizon | `100 steps = 10 h` |

## Reward and success

Default reward: `regulation`, `-control_dt * mean(((output-reference)/scale)**2)`,
with an additional `100` penalty on a safety violation. See the
[final-window success rule](../user-guide.md#metrics-and-ranking) for how these bands are evaluated.

| Controlled output | Error scale | Success tolerance |
|---|---|---|
| Stage 5 liquid concentration | 0.45 | 0.009 |

Tolerances are 2% of the error scales; safety limits are listed separately below.

## Controller defaults

| Controller setting                | Value                                                                       |
| --------------------------------- | --------------------------------------------------------------------------- |
| PI liquid-flow `(Kp, Ki, Kd)`     | `(1.0, 10.0, 0)`; fixed default-action bias                                 |
| PI gas flow                       | Held at normalized `0.5`, zero feedback gains                               |
| MPC prediction / replanning       | 5 × 0.1 h actions / every step                                              |
| MPC move weights / steady penalty | `[0.05, 2.0]` / zero                                                        |

## Training variation

| Option | Sampling |
|---|---|
| `randomize=True` | Default interior equilibrium → feasible sampled target; 100 steps |
| `boundary_probability=p` | Fraction `p` starts with low stage-5 concentration |
| `disturbance=True` | All 3 disturbances; start step `23–40`, duration `33–min(53, 80-start)`, restored by 80 |

Noise, delay, and faults use the [shared options](../user-guide.md#inspect-and-configure-an-environment).

## Benchmarks

| Benchmark | Protocol | Steps / physical duration |
|---|---|---|
| `tracking` | `CX5=0.30` equilibrium → sampled target | 100 / 10 h |
| `disturbance-rejection` | Feed concentrations and mass-transfer changes, then restoration | 580 / 58 h |
| `boundary-safety` | Start at `CX5=0.01–0.04`; recover toward `0.30` | 100 / 10 h |

Ranking: **unsafe rate → mean cumulative return**. Standard cases: seeds `0–19`.
[Shared evaluation rules](../user-guide.md#metrics-and-ranking).

### Test conditions

| Setting | Range / rule |
|---|---|
| Tracking envelope | Target `0.12–0.44`, minimum move `0.05` |
| Disturbance timing | Start `140–240`, duration `200–min(320, 464-start)` steps |
| Disturbance values | Liquid-feed concentration `0.45–0.75`, gas-feed `0.02–0.09`, mass-transfer coefficient `3.5–6.5` |
| Recovery allowance | Restore by step 464 (46.4 h); 58 recovery steps before final 58-step success window |

## Parameters and model scope

Query `aiogym.list_parameters("extraction")` or `env.parameters` on an existing environment.

Literature-derived normalized model; not calibrated against plant measurements.

## Run this scenario

[Train](../user-guide.md#3-train-and-compare) · [Compare a checkpoint](../user-guide.md#evaluate-a-saved-model)
