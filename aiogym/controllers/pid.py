"""Matrix PID baseline controller."""
from __future__ import annotations

import numpy as np

from ._context import controller_inputs
from aiogym.core.model import pid_step


def resolve_pid_config(env, defaults, overrides):
    """Compile named terms, then apply any user-specified kp, ki or kd matrix."""
    config = {**defaults, **overrides}
    if "matrix_terms" in config:
        actions = [row["name"] for row in env.model.action_schema()]
        outputs = [row["name"] for row in env.model.output_schema()]
        matrices = {name: np.zeros((len(actions), len(outputs))) for name in ("kp", "ki", "kd")}

        def index(names, channel, kind):
            try:
                return names.index(channel)
            except ValueError as error:
                raise ValueError(f"unknown PID {kind} {channel!r}") from error

        for term in config.pop("matrix_terms"):
            row = index(actions, term["actuator"], "actuator")
            column = index(outputs, term["output"], "output")
            for name, matrix in matrices.items():
                matrix[row, column] += float(term[name])
        config.update({name: overrides.get(name, matrix) for name, matrix in matrices.items()})
    if "kp" not in config:
        raise ValueError(f"scenario {env.scenario.id!r} has no PID controller")
    return config


class PIDPolicy:
    """MIMO PID policy whose output belongs directly to ``env.action_space``."""

    name = "pid"

    def __init__(
        self,
        env,
        *,
        kp,
        ki=None,
        kd=None,
        bias=None,
        tracking_steady_state_bias=False,
    ):
        self.env = env
        if not isinstance(tracking_steady_state_bias, bool):
            raise TypeError("PID tracking_steady_state_bias must be a boolean")
        self.tracking_steady_state_bias = tracking_steady_state_bias
        action_dim = int(env.action_space.shape[0])
        output_dim = len(env.model.outputs(env.model.initial_state()))
        self.kp = _gain_matrix("kp", kp, action_dim, output_dim)
        self.ki = _gain_matrix(
            "ki", np.zeros_like(self.kp) if ki is None else ki, action_dim, output_dim
        )
        self.kd = _gain_matrix(
            "kd", np.zeros_like(self.kp) if kd is None else kd, action_dim, output_dim
        )
        if bias is None or (isinstance(bias, str) and bias == "default_action"):
            bias = env.model.default_action()
        self.bias = np.asarray(bias, dtype=float)
        if self.bias.shape != (action_dim,):
            raise ValueError(
                f"PID bias must have shape {(action_dim,)}, got {self.bias.shape}"
            )
        self.reset()

    def reset(self, seed=None):
        del seed
        self.integral = np.zeros(self.env.action_space.shape, dtype=float)
        self.previous_measurement = None
        self.active_bias = self.bias.copy()
        self.bias_reference = None

    def act(self, observation, context):
        measured, setpoint = controller_inputs(
            self.env,
            observation,
            context,
        )
        measurement = np.asarray(measured["y"], dtype=float).reshape(-1)
        reference = np.asarray(setpoint["y_sp"], dtype=float).reshape(-1)
        if reference.shape != measurement.shape:
            raise ValueError("PID reference and observation shapes must match")
        if self.tracking_steady_state_bias and (
            self.bias_reference is None
            or not np.array_equal(reference, self.bias_reference)
        ):
            steady_action = self.env.model.tracking_steady_state_action(reference)
            if steady_action is None:
                raise ValueError(
                    "PID reference has no feasible tracking steady-state action"
                )
            candidate_bias = np.asarray(
                self.env.model.action_vector(steady_action), dtype=float
            )
            if candidate_bias.shape != self.bias.shape or not np.all(
                np.isfinite(candidate_bias)
            ):
                raise ValueError(
                    "PID tracking steady-state action must match the action interface"
                )
            if np.any(candidate_bias < self.env.action_space.low) or np.any(
                candidate_bias > self.env.action_space.high
            ):
                raise ValueError(
                    "PID tracking steady-state action must belong to the action space"
                )
            self.active_bias = candidate_bias
            self.bias_reference = reference.copy()
            self.integral.fill(0.0)
        action, self.integral = pid_step(
            measurement,
            reference,
            integral=self.integral,
            previous_measurement=self.previous_measurement,
            kp=self.kp,
            ki=self.ki,
            kd=self.kd,
            bias=self.active_bias,
            dt=float(self.env.control_dt),
            low=self.env.action_space.low,
            high=self.env.action_space.high,
        )
        self.previous_measurement = measurement.copy()
        return action

    def metadata(self):
        metadata = {
            "id": "pid",
            "kind": "matrix_pid",
            "kp": self.kp.tolist(),
            "ki": self.ki.tolist(),
            "kd": self.kd.tolist(),
            "bias": self.bias.tolist(),
        }
        if self.tracking_steady_state_bias:
            metadata["feedforward"] = "tracking_steady_state_action_on_reference_change"
        return metadata


def _gain_matrix(name, value, rows, columns):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (rows, columns):
        raise ValueError(
            f"PID {name} must have shape {(rows, columns)}, got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"PID {name} must contain only finite values")
    return matrix


__all__ = ["PIDPolicy", "pid_step"]
