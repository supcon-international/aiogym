"""Cascade flow/temperature mapping for the shared PI execution layer."""
import math

import numpy as np

from aiogym.core.setpoint import SetpointModel

FLOW_NAMES = ("FT101", "FT12", "FT23", "FT34")
SP_NAMES = (*FLOW_NAMES, "T1", "T2", "T3")


class CascadeSetpointModel(SetpointModel):
    pid_steps = 5
    mpc_config = {
        "prediction_horizon": 20, "solve_every": 1,
        "move_supp": [0.05] * 4 + [0.002] * 3,
        "cv_scale": [0.1] * 3 + [5.0] * 3,
        "q_y": [3.0, 3.0, 3.0, 2.0, 2.5, 4.0],
    }
    action_names = tuple(f"{name}_SP" for name in SP_NAMES)
    action_units = dict(zip(action_names, ["L/min"] * 4 + ["degC"] * 3))
    action_bounds = dict(zip(action_names, [(2.0, 6.0)] * 4 + [(0.0, 80.0)] * 3))

    def __init__(self, plant, pid_dt):
        flow_limits = np.array([
            plant.p["pump_flow_max"] * 1.4,
            *(cv * 1.5 * math.sqrt(0.5 + head)
              for cv, head in zip(plant.p["cv_valves"], plant.p["gravity_drop"])),
        ]) * 60000
        super().__init__(
            plant, pid_dt,
            kp=np.diag([0.001, 0.01, 0.01, 0.01, 0.5, 0.5, 0.5]),
            ki=np.diag([0.0005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005]),
            error_span=np.concatenate((np.maximum(flow_limits, 6.0), [90.0] * 3)),
        )

    def action_metadata(self):
        return {
            name: {"description": f"Local PI setpoint for {source}",
                   "enabled": True if i < 4 else bool(self.plant.heater[i - 4])}
            for i, (name, source) in enumerate(zip(self.action_names, SP_NAMES))
        }

    def observation_schema(self):
        rows = super().observation_schema()
        return [*rows, *({"name": f"{name}_flow", "unit": "normalized", "kind": "measurement",
                         "low": 0.0, "high": 1.0} for name in FLOW_NAMES)]

    def observation_metadata(self):
        return {**super().observation_metadata(), **{
            f"{name}_flow": {"description": f"Measured {name} flow, excluding bypass paths",
                            "physical_unit": "L/min", "normalization": f"flow / {scale * 60000:g}"}
            for name, scale in zip(FLOW_NAMES, self.p["flow_observation_scale"])
        }}

    def observation(self, state, reference, previous_action, disturbances, *, remaining_time=0.0):
        values = super().observation(state, reference, previous_action, disturbances, remaining_time=remaining_time)
        flow = self.feedback(state[:8], state[15:22], disturbances)[:4]
        return [*values, *(flow / (np.asarray(self.p["flow_observation_scale"]) * 60000))]

    def feedback(self, state, action, disturbances):
        info = self.plant.process_info(state, action, disturbances)
        return np.array([*(info[f"{name}_flow_m3s"] * 60000 for name in FLOW_NAMES),
                         *np.asarray(state)[[1, 3, 5]]])
