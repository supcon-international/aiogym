# Experimental heated Cascade

`scenario = "experimental/cascade"` · [User guide](../user-guide.md)

This opt-in simulation supports development toward a physical laboratory
platform. The plant equations and control interfaces live in
`experiments/cascade/scenario/`. Select the simulation through the shared
environment entry point:

```python
import aiogym

with aiogym.make_env("experimental/cascade") as env:
    observation, info = env.reset(seed=0)
    print(env.observations)
```

Use `experimental/cascade` in `aiogym.list_info()` to inspect the environment.
The default scenario list contains only the built-in scenarios.

## Choose a control mode

Choose the control mode when creating the environment:

| `control` | Policy action | Decision interval |
|---|---|---|
| `"direct"` (default) | Pump, valve and heater commands | 2 s |
| `"setpoint"` | `[FT101_SP, FT12_SP, FT23_SP, FT34_SP, T1_SP, T2_SP, T3_SP]`; flows in L/min, temperatures in degC | 10 s |

Flow setpoints range from 2 to 6 L/min; temperature setpoints range from 0 to
80 degC. Flow targets refer to the metered pump and valve paths, excluding bypass
flows.

In setpoint mode, RL or MPC chooses flow and temperature setpoints. Lower PID
loops use PI (derivative gain zero) and operate the pump, valves and available heaters every 2 seconds. The task
still measures tracking of the original tank-level and temperature targets;
changing the policy's setpoints does not change those targets. MPC accounts for
the lower control loops when selecting setpoints.

To replay a fixed case, save the complete `info["episode_spec"]` from reset.
Load the JSON as `case` and call `env.reset(options={"episode": case})` on an
ordinary setpoint environment with the same parameters. An in-memory
`env.unwrapped.episode` works with the same call. The case carries PI integrals,
previous actuator commands and opening setpoints. Its horizon and event indices
count 10-second decisions. A nested `pid_episode` retains the exact 2-second
timing when an event or the time limit falls between decisions. The final
interval reports average power over the seconds actually simulated.

The default heater configuration enables H1 only. Enable H2 and H3 with
`parameters={"heater": [1, 1, 1]}` to use their independent temperature loops.
Inspect `env.actions` and `env.observations` for the selected interface and bounds.
Setpoint mode accepts MPC, learned policies, `hold`, and `random`; its PID loops
are already part of the environment. Assess their performance for the chosen
operating conditions before using them as a baseline.

## Keep the process running

Use `continuing=True` to remove the ordinary simulation's time limit. Plant and
PID state persist across decisions; safety violations still terminate the run.
Each `step()` advances simulated time, so the plant advances when the program
calls it. The option does not start a background process or connect to hardware.

```python
import aiogym

with aiogym.make_env(
    "experimental/cascade",
    control="setpoint",
    continuing=True,
    parameters={"heater": [1, 1, 1]},
) as env:
    policy = aiogym.make_controller("mpc", env=env)
    observation, info = env.reset(seed=0)
    policy.reset(seed=0)
    for _ in range(60):
        setpoints = policy.act(observation, {"reference": info["reference"]})
        observation, reward, terminated, truncated, info = env.step(setpoints)
        if terminated or truncated:
            break
```

The loop limits this example to 60 decisions; it does not impose an environment
time limit. Calling `reset()` starts a new process run. Direct control also
accepts `continuing=True`. Benchmarks retain their fixed durations and do not
accept this option. For a finite diagnostic window, `evaluate()` and `collect()`
accept `max_steps`; their step count is measured in the selected mode's decisions.
Use a finite environment to evaluate success rates: ending a diagnostic window
does not complete a continuous task, so its `control_success` remains zero.

## Physical interface

```mermaid
flowchart LR
    R[Dynamic reservoir] -->|P101 / FT101| T1[Tank 1 + H1]
    T1 -->|V12 / FT12| T2[Tank 2 + H2]
    T2 -->|V23 / FT23| T3[Tank 3 + H3]
    T3 -->|V34 / FT34| R
```

Same hydraulic equipment as [Three-Tank](../scenarios/three_tank.md), plus independently
commanded `2 kW` heaters. Default availability is H1 only.

| Interface | Ordered values / units |
|---|---|
| Physical state | `[h1, T1, h2, T2, h3, T3, reservoir_volume, reservoir_temperature]`; m, degC, m^3 |
| Output / reference | `[h1, h2, h3, T1, T2, T3]` |
| Direct action | `[P101, V12, V23, V34, H1, H2, H3]`, each in `[0, 1]` |
| Direct observation | `[h1, T1, h2, T2, h3, T3, FT101, FT12, FT23, FT34, h1_sp, h2_sp, h3_sp, T1_sp, T2_sp, T3_sp]` |
| Direct observation scaling | All observations `[0, 1]`; flowmeters use `0–10 L/min` |
| Setpoint observation | 32 values: 8 physical states, 7 PI integrals, 7 previous actual actuator commands, 6 task references, 4 measured flows |
| Reservoir observation | Hidden in direct mode; inspect `info["reservoir_volume_m3"]` / `info["reservoir_temperature"]`. Included explicitly in setpoint observations |
| Timing | Direct control / lower PID `2 s`; setpoint decisions `10 s` |
| Heater availability | Binary `parameters={"heater": [1, 0, 0]}`; direct interface always 16 observations / 7 actions |

Unavailable heaters deliver no heat. Bypass positions and ambient conditions
are available for diagnostics in `info["disturbance"]`.
In setpoint mode, `info["applied_action"]` contains the setpoints supplied to PID;
`info["applied_actuator_action"]` contains the actual pump, valve and heater commands.

## Physical balances and safety

| Balance / equipment | Behavior |
|---|---|
| Hydraulic path | Pump → Tank 1 → Tank 2 → Tank 3 → reservoir; passive overflow returns directly to reservoir |
| BV12/BV23/BV34 | Parallel bypass disturbances; outlet meters measure valve flow only |
| Tank heat balance | Inlet mixing + electrical heat × efficiency − ambient loss |
| Reservoir | Dynamic liquid/energy inventory; default `90 L` at ambient `20 degC`, capacity `180 L` |
| Heat loss | `40 W/K` per tank and reservoir |
| Makeup / drain / reservoir overflow | None; total liquid is conserved |

| Safety condition | Response |
|---|---|
| High process-tank level | Same pump trip and overflow rules as Three-Tank |
| Heater tank level `< 0.10 m` | Disable that heater |
| Heater tank temperature `≥ 80 degC` | Disable that heater; interlock alone is not terminal |
| Tank level outside `0–0.50 m` | Terminate |
| Reservoir outside `0–180 L` | Terminate |
| Any tank/reservoir temperature `< 0` or `≥ 90 degC` | Terminate |

Step diagnostics include actual electrical power, liquid heat input, and per-heater interlocks.

## Default task

| Setting | Value |
|---|---|
| Initial levels / flow | All `0.225 m` / common `3 L/min` |
| Initial temperatures | Closed recirculating steady state, including reservoir |
| Target from reset | Levels `(0.30, 0.25, 0.325) m` plus reachable heated temperature profile |
| Target reservoir volume | Derived from liquid conservation |
| Duration | `1200 s` unless `continuing=True`; direct control uses 600 steps |

## Reward and success

| `regulation` component | Definition |
|---|---|
| Output error scales | Levels `0.1 m` each; temperatures `5 degC` each; shared by reward/IAE/ISE/final error |
| Success / settling bands | Levels `0.005 m` each; temperatures `0.2 degC` each |
| Control success | Safe completion, all 6 outputs inside bands for final 10% of planned steps |
| Safety termination | `2.0 × remaining physical seconds + 100.0` penalty; continuous runs retain the `100.0` penalty |

[Tracking metrics and success](../user-guide.md#metrics-and-ranking).

## Direct controller defaults

| Setting | PI (`pid`) | MPC |
|---|---|---|
| Hydraulics | Pump fixed at target flow; valve level feedback | Joint input optimization |
| Temperature control | H1 responds to all three temperatures; H2/H3 use local loops when available | Controls all six outputs together |
| Prediction / replanning | Every control step | 20 × 2 s actions = 40 s; execute 2, replan every 4 s |
| Move weights | — | Pump/valves `25`; heaters `2`; first move relative to previous issued action |
| Steady-input weights | — | `0.5` per actuator |

## Training variation

| Option / protocol         | Behavior                                                                                                 |
| ------------------------- | -------------------------------------------------------------------------------------------------------- |
| `randomize=True`          | Complete hydraulic/thermal equilibrium → feasible target; finite runs last 1200 s                        |
| Formal tracking benchmark | 4200 s for full settling                                                                                |
| `boundary_probability=p`  | Fraction `p` starts near the high-level boundary                                                          |
| `disturbance=True`        | Reduce pump capacity and available-heater efficiencies, lower ambient temperature, then restore defaults |
| Noise / delay / fault     | Independent [channel options](../user-guide.md#inspect-and-configure-an-environment)                     |

In setpoint mode, noise and delay affect the upper-level observations and
setpoint commands. Faults reduce physical actuator effectiveness, so the local
PI loops can respond to the resulting flow or temperature error. Each 10-second
decision executes five lower PID updates. Fault durations use the 2-second
actuator interval; delay durations use the 10-second decision interval.

## Train a setpoint policy

Use the same mode and physical parameters for training and validation. A
continuous training run uses a separate finite validation environment:

```python
import aiogym

parameters = {"heater": [1, 1, 1]}
with (
    aiogym.make_env(
        "experimental/cascade", control="setpoint", parameters=parameters,
        randomize=True, continuing=True,
    ) as training_env,
    aiogym.make_env(
        "experimental/cascade", control="setpoint", parameters=parameters,
        randomize=True,
    ) as validation_env,
):
    result = aiogym.train(
        env=training_env, algorithm="sac", steps=20_000, seed=0,
        evaluation_env=validation_env,
        output="runs/cascade/setpoint-sac",
    )
    print(result["best_checkpoint"])
```

Choose a new output directory for each run. Load and evaluate the resulting
policy with `control="setpoint"` and the same physical parameters. Use finite
environments for validation and full-episode success comparisons. A new training
call starts from an environment reset; it does not resume a running plant.

To evaluate MPC on the fixed tracking benchmark with the same control mode:

```python
with aiogym.make_env("experimental/cascade", control="setpoint", benchmark="tracking") as env:
    mpc = aiogym.make_controller("mpc", env=env)
    result = aiogym.evaluate(env=env, policies={"mpc": mpc}, seeds=[0, 1, 2])
```

## Direct-control training settings

Use the [training recipe](../user-guide.md#3-train-and-compare) from the repository
root with the following scenario and settings. Replace its `root = ...` line with the one below so the
output path retains the short scenario name:

```python
import json
from pathlib import Path

scenario = "experimental/cascade"
root = Path("runs") / "cascade"
training_steps = 150_000
algorithm_settings = json.loads(
    Path("experiments/cascade/cascade-sac-nstep5.json").read_text()
)
record_interval = 500
validation_interval = 5_000
```

The SAC configuration uses `gamma=0.99900025` and five-step returns at the
2-second control interval, giving a 10-second return window. This is a
scenario baseline configuration; assess learned performance on held-out cases
and across independent training seeds.

For **RLPD**, separately follow the [collection recipe](../user-guide.md#collect-and-use-a-dataset)
with `make_env("experimental/cascade", randomize=True)`, `policy="mpc"`, `episodes=100`,
`seed=2_000`, and a new Dataset path. This
produces 60,000 transitions if every episode completes. Supply that Dataset to
the [RLPD tutorial](../rlpd.md), using `algorithm_settings = {}` or RLPD options
in place of the SAC configuration above. Online SAC does not use this collection step.
Checkpoints and Datasets must retain the same control interval and policy interface.

## Benchmarks

| Benchmark | Protocol | Duration |
|---|---|---|
| `tracking` | Full steady start → feasible six-output target at common `2–6 L/min` flow | 4200 s |
| `disturbance-rejection` | Default point, simultaneous pump/heater/ambient changes, then restoration | 2000 s |
| `boundary-safety` | Start near the high-level boundary with active heating | 1200 s |

Ranking: **mean unsafe rate → settling rate → mean cumulative return**.
An equally safe controller settling more cases ranks ahead even with lower return.
[Shared evaluation rules](../user-guide.md#metrics-and-ranking).

### Tracking conditions

| Setting | Range / rule |
|---|---|
| Initial / target levels | `0.125–0.40 m`; each level moves ≥ `0.05 m` |
| Steady actions | Hydraulics and available heaters `0.02–0.85`; unavailable heaters exactly zero |
| Heating conditions | Available-heater duties `5–80%`; reachable temperatures depend on flow |
| Minimum temperature move | `1 degC` where an upstream available heater can influence the tank; otherwise passive equilibrium |
| Target-minus-start temperature | T1 `-4.5–6.5 degC`, T2 `-3.5–5 degC`, T3 `-3–3.5 degC` |

## Parameters and model scope

Query `aiogym.list_parameters("experimental/cascade")`; ordinary environments accept
`parameters={...}`. Heater availability accepts any binary vector of length 3.
Formal benchmarks freeze `[1, 0, 0]` and all other model parameters.

```python
import aiogym

with aiogym.make_env("experimental/cascade", parameters={"heater": [1, 0, 1]}) as env:
    print(env.parameters["heater"])
```

| Parameter group | Includes |
|---|---|
| Heating | Availability, powers, heat losses, low-level permissive, temperature trip/hard limit |
| Reservoir | Capacity, initial inventory, heat loss, ambient temperature |

<details>
<summary>Start an ordinary simulation from a chosen physical state</summary>

```python
with aiogym.make_env(
    "experimental/cascade",
    initial_state=[0.20, 25.0, 0.25, 28.0, 0.30, 32.0, 0.09, 20.0],
) as env:
    observation, info = env.reset(seed=0)
    print(info["reservoir_volume_m3"], info["reservoir_temperature"])
```

`initial_state` changes the starting state. To use it, omit `randomize` and
`benchmark`; those modes choose their own initial conditions.

</details>

## Run this scenario

[Train](../user-guide.md#3-train-and-compare) · [Compare a checkpoint](../user-guide.md#evaluate-a-saved-model)
