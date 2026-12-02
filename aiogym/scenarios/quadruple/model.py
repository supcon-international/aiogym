"""Public quadruple-tank process model."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Any

import numpy as np

from aiogym.core.information import state_limit_rules
from aiogym.core.model import PhysicsModelBase, resolve_parameters


class QuadrupleModel(PhysicsModelBase):
    """Johansson quadruple-tank model with validated parameter overrides.

    Internal units are cm, cm², cm³/s, V and s. Normalized actions in [0, 1]
    map to physical pump voltage through max_voltage.
    """

    scenario = "quadruple"
    n = 4
    dt_micro = 0.1
    state_names = ("h1", "h2", "h3", "h4")
    state_units = {name: "cm" for name in state_names}
    state_bounds = {name: (0.0, 20.0) for name in state_names}
    action_names = ("pump_1_voltage", "pump_2_voltage")
    action_units = {name: "normalized_voltage" for name in action_names}
    action_bounds = {name: (0.0, 1.0) for name in action_names}
    action_kinds = {name: "pump" for name in action_names}
    output_names = ("lower_tank_1_level", "lower_tank_2_level")
    output_units = {name: "cm" for name in output_names}
    output_bounds = {name: (0.0, 20.0) for name in output_names}
    input_disturbances = (
        {
            "name": "pump_flow_factor",
            "event": "pump_capacity_shift",
            "unit": "fraction",
            "bounds": (0.7, 1.3),
            "default": 1.0,
            "description": "common multiplicative pump-flow change",
        },
        {
            "name": "outlet_area_factor",
            "event": "outlet_restriction_shift",
            "unit": "fraction",
            "bounds": (0.7, 1.3),
            "default": 1.0,
            "description": "common multiplicative outlet-area change",
        },
    )

    parameter_units = MappingProxyType(
        {
            "tank_area": "cm^2",
            "outlet_area": "cm^2",
            "pump_gain": "cm^3/(s*V)",
            "gamma": "fraction",
            "gravity": "cm/s^2",
            "max_voltage": "V",
            "max_level": "cm",
            "nominal_voltage": "V",
        }
    )

    parameter_metadata = {
        'tank_area': ('Horizontal cross-sectional areas of tanks 1 through 4', 'Four finite positive values'),
        'outlet_area': ('Outlet-orifice areas of tanks 1 through 4', 'Four finite positive values'),
        'pump_gain': ('Volumetric flow per volt for pumps 1 and 2', 'Two finite positive values'),
        'gamma': ('Fractions of pump flows directed to the corresponding lower tanks', 'Two finite values in [0, 1]'),
        'gravity': ('Gravitational acceleration', 'Finite number > 0'),
        'max_voltage': ('Maximum pump voltage', 'Finite number > 0; >= every nominal_voltage'),
        'max_level': ('Upper liquid-level threshold for episode termination', 'Finite number > 0'),
        'nominal_voltage': ('Pump voltages used for the default equilibrium', 'Two finite values in [0, max_voltage]'),
    }
    variable_descriptions = {
        'h1': 'Liquid level in lower tank 1',
        'h2': 'Liquid level in lower tank 2',
        'h3': 'Liquid level in upper tank 3',
        'h4': 'Liquid level in upper tank 4',
        'lower_tank_1_level': 'Liquid level in lower tank 1',
        'lower_tank_2_level': 'Liquid level in lower tank 2',
        'pump_1_voltage': 'Normalized voltage command for pump 1',
        'pump_2_voltage': 'Normalized voltage command for pump 2',
    }

    def action_metadata(self):
        return {name: {"interpretation": f"Pump voltage = action * {self.p['max_voltage']:g} V"} for name in self.action_names}

    def observation_metadata(self):
        rows = super().observation_metadata()
        for output in self.output_names:
            rows[f"{output}_tracking_error"] = {
                "description": f"Normalized tracking error: {self.variable_descriptions[output]}",
                "source": output,
                "normalization": "normalized measurement - normalized reference",
            }
        return rows

    def safety_metadata(self):
        return state_limit_rules({name: (0.0, self.p["max_level"]) for name in self.state_names}, self.state_units)

    def __init__(self, parameters: Mapping[str, Any] | None = None):
        self.p = {
            "tank_area": [28.0, 32.0, 28.0, 32.0],
            "outlet_area": [0.071, 0.057, 0.071, 0.057],
            "pump_gain": [3.33, 3.35],
            "gamma": [0.70, 0.60],
            "gravity": 981.0,
            "max_voltage": 10.0,
            "max_level": 20.0,
            "nominal_voltage": [3.0, 3.0],
        }
        self._parameter_defaults = deepcopy(self.p)
        self.p = _resolved_parameters(self.p, parameters)
        self._resolved_parameters = MappingProxyType(
            {
                name: tuple(value) if isinstance(value, list) else value
                for name, value in self.p.items()
            }
        )

    @property
    def resolved_parameters(self) -> Mapping[str, Any]:
        return self._resolved_parameters

    def parameter(self, name):
        try:
            return deepcopy(self.p[str(name)])
        except KeyError as error:
            raise KeyError(f"unknown quadruple parameter {name!r}") from error

    def observation_schema(self):
        state = self.state_schema()
        reference = self.output_schema()
        return [
            *({**row, "kind": "measurement", "low": 0.0, "high": 1.0} for row in state),
            *(
                {
                    **row,
                    "name": f"{row['name']}_setpoint",
                    "kind": "reference",
                    "low": 0.0,
                    "high": 1.0,
                }
                for row in reference
            ),
            *(
                {
                    "name": f"{row['name']}_tracking_error",
                    "kind": "derived",
                    "unit": "normalized_error",
                    "low": -1.0,
                    "high": 1.0,
                }
                for row in reference
            ),
        ]

    def observation(self, state, reference, previous_action, disturbances, *, remaining_time=0.0):
        del previous_action, disturbances
        state_rows = self.state_schema()
        normalized_state = [
            (float(value) - float(row["low"]))
            / (float(row["high"]) - float(row["low"]))
            for value, row in zip(state, state_rows)
        ]
        reference_rows = self.output_schema()
        normalized_reference = [
            (float(value) - float(row["low"]))
            / (float(row["high"]) - float(row["low"]))
            for value, row in zip(reference, reference_rows)
        ]
        normalized = np.clip([*normalized_state, *normalized_reference], 0.0, 1.0)
        error = normalized[:2] - normalized[4:6]
        return [*normalized.tolist(), *error.tolist()]

    def recompute_derived_observation(self, observation):
        values = np.asarray(observation, dtype=float).copy()
        values[6:] = values[:2] - values[4:6]
        return values

    def measurement(self, state, disturbances=None):
        context = self._resolve_disturbances(
            {} if disturbances is None else disturbances
        )
        display = self.display_outputs(state)
        return {
            "x": list(state),
            "levels": list(display["levels"]),
            "temps": list(display["temps"]),
            "y": list(self.outputs(state)),
            **context,
        }

    def tracking_steady_state_action(self, reference, disturbances=None):
        """Return the nominal steady input associated with lower-tank targets.

        The inverse uses the two steady lower-tank flow balances.  It is
        especially useful in the nonminimum-phase configuration, where a short
        prediction horizon otherwise rewards the inverse response and can pick
        the wrong pump allocation before the eventual benefit is visible.
        Returns ``None`` when the steady-state map is singular and no unique
        target-specific input exists.
        """

        target = [max(float(value), 0.0) for value in reference]
        if len(target) != 2:
            raise ValueError(f"quadruple y_sp must contain 2 values, got {len(target)}")
        a = self.p["outlet_area"]
        k1, k2 = (float(value) for value in self.p["pump_gain"])
        gamma1, gamma2 = (float(value) for value in self.p["gamma"])
        g = float(self.p["gravity"])
        required = [float(a[i]) * math.sqrt(2.0 * g * target[i]) for i in range(2)]
        matrix = (
            (gamma1 * k1, (1.0 - gamma2) * k2),
            ((1.0 - gamma1) * k1, gamma2 * k2),
        )
        determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
        if abs(determinant) < 1e-12:
            # At the zero boundary the lower-tank steady-state map is singular,
            # so there is no unique target-specific steady action to score.
            return None
        v1 = (required[0] * matrix[1][1] - matrix[0][1] * required[1]) / determinant
        v2 = (matrix[0][0] * required[1] - required[0] * matrix[1][0]) / determinant
        vmax = float(self.p["max_voltage"])
        return [max(0.0, min(1.0, v1 / vmax)), max(0.0, min(1.0, v2 / vmax))]

    def tracking_steady_state_state(self, reference, disturbances=None):
        action = self.tracking_steady_state_action(reference, disturbances)
        if action is None:
            return None
        maximum = float(self.p["max_voltage"])
        return self.equilibrium_state([value * maximum for value in action])

    def constraint_costs(self, state, disturbances=None):
        context = self._resolve_disturbances(
            {} if disturbances is None else disturbances
        )
        display = self.display_outputs(state)
        reasons = self.hard_termination_reasons(
            state,
            display["levels"],
            display["temps"],
            context,
        )
        return {str(reason): 1.0 for reason in reasons}

    def hard_termination_reasons(self, x, levels, temps, env):
        del levels, temps, env
        values = [float(value) for value in x]
        reasons = []
        if any(value < 0.0 for value in values):
            reasons.append("negative_level")
        if any(value > float(self.p["max_level"]) for value in values):
            reasons.append("tank_overflow_limit")
        return tuple(reasons)

    def safety_margins(self, state, disturbances=None):
        del disturbances
        maximum = float(self.p["max_level"])
        values = [float(value) for value in state]
        return {
            **{
                f"tank_{index + 1}_lower": value / maximum
                for index, value in enumerate(values)
            },
            **{
                f"tank_{index + 1}_upper": (maximum - value) / maximum
                for index, value in enumerate(values)
            },
        }

    def step_info(self, state, action, disturbances=None):
        context = self._resolve_disturbances(
            {} if disturbances is None else disturbances
        )
        display = self.display_outputs(state)
        applied = self.default_action() if action is None else action
        info = self.process_info(
            state,
            display["levels"],
            display["temps"],
            context,
        )
        info["y"] = list(self.outputs(state))
        info["energy_kw"] = self.action_energy_kw(applied, state, context)
        return info

    @property
    def height_max(self):
        return [float(self.p["max_level"])] * 4

    @property
    def phase_configuration(self):
        total = float(sum(self.p["gamma"]))
        if total > 1.0:
            return "minimum-phase"
        if total < 1.0:
            return "nonminimum-phase"
        return "zero-at-origin"

    def default_action(self):
        maximum = float(self.p["max_voltage"])
        return [float(value) / maximum for value in self.p["nominal_voltage"]]

    def equilibrium_state(self, voltage=None):
        """Return the exact nonlinear equilibrium for a physical voltage pair."""

        a = self.p["outlet_area"]
        k = self.p["pump_gain"]
        gamma = self.p["gamma"]
        g = float(self.p["gravity"])
        values = self.p["nominal_voltage"] if voltage is None else voltage
        v1, v2 = (float(value) for value in values)
        q3 = (1.0 - gamma[1]) * k[1] * v2
        q4 = (1.0 - gamma[0]) * k[0] * v1
        h3 = (q3 / a[2]) ** 2 / (2.0 * g)
        h4 = (q4 / a[3]) ** 2 / (2.0 * g)
        q1 = gamma[0] * k[0] * v1 + q3
        q2 = gamma[1] * k[1] * v2 + q4
        h1 = (q1 / a[0]) ** 2 / (2.0 * g)
        h2 = (q2 / a[1]) ** 2 / (2.0 * g)
        return [h1, h2, h3, h4]

    def initial_state(self):
        return self.equilibrium_state()

    def default_setpoint_vector(self):
        return list(self.outputs(self.initial_state()))

    def _dynamics(self, x, u, env):
        A = self.p["tank_area"]
        a = self.p["outlet_area"]
        k = self.p["pump_gain"]
        gamma = self.p["gamma"]
        g = self.p["gravity"]
        vmax = self.p["max_voltage"]
        pump_factor = env["pump_flow_factor"]
        outlet_factor = env["outlet_area_factor"]
        voltage = [u[i] * vmax for i in range(2)]
        outlet = [
            outlet_factor * a[i] * math.sqrt(2.0 * g * max(x[i], 0.0)) for i in range(4)
        ]
        pump = [pump_factor * k[i] * voltage[i] for i in range(2)]
        return [
            (-outlet[0] + outlet[2] + gamma[0] * pump[0]) / A[0],
            (-outlet[1] + outlet[3] + gamma[1] * pump[1]) / A[1],
            (-outlet[2] + (1.0 - gamma[1]) * pump[1]) / A[2],
            (-outlet[3] + (1.0 - gamma[0]) * pump[0]) / A[3],
        ]

    def display_outputs(self, x):
        return {"levels": [max(float(x[i]), 0.0) for i in range(4)], "temps": []}

    def outputs(self, x):
        return [max(float(x[0]), 0.0), max(float(x[1]), 0.0)]

    def clamp_state(self, x):
        return [max(float(value), 0.0) for value in x]

    def process_info(self, x, levels, temps, env):
        return {
            "quadruple_phase_configuration": self.phase_configuration,
            "pump_flow_factor": env["pump_flow_factor"],
            "outlet_area_factor": env["outlet_area_factor"],
        }


def _resolved_parameters(defaults, overrides):
    resolved = resolve_parameters(defaults, overrides, scenario="quadruple")
    for name in ("tank_area", "outlet_area", "pump_gain"):
        if any(value <= 0.0 for value in resolved[name]):
            raise ValueError(f"quadruple parameter {name!r} must be positive")
    for name in ("gravity", "max_voltage", "max_level"):
        if resolved[name] <= 0.0:
            raise ValueError(f"quadruple parameter {name!r} must be positive")
    if any(value < 0.0 or value > 1.0 for value in resolved["gamma"]):
        raise ValueError("quadruple parameter 'gamma' must stay within [0, 1]")
    if any(
        value < 0.0 or value > resolved["max_voltage"]
        for value in resolved["nominal_voltage"]
    ):
        raise ValueError("quadruple nominal_voltage must stay within max_voltage")
    return resolved


__all__ = ["QuadrupleModel"]
