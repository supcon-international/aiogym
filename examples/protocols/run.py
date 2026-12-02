"""Run one small platform-protocol example from the repository root."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np

import aiogym


def fit_fixed_openings(train_cases):
    """Fit one constant command to the initial settings of the source cases."""
    commands = []
    for group in train_cases:
        with closing(aiogym.make_env(group["scenario"], benchmark=group["benchmark"])) as env:
            for seed in group["seeds"]:
                _, info = env.reset(seed=seed)
                commands.append(info["episode_spec"]["initial_action"])
    command = np.mean(commands, axis=0).astype(np.float32)
    return aiogym.FunctionPolicy(
        lambda observation, context: command.copy(),
        metadata={"id": "mean_starting_command", "action": command.tolist()},
    )


class ValveFlowController:
    """Three-tank feedback law with one online estimate for the V12 valve."""

    def __init__(self, *, identify=True):
        self.v12_coefficient = 0.0005
        self.identify = identify

    def reset(self, seed=None):
        pass  # No short-term controller state.

    def act(self, observation, context):
        levels = 0.5 * observation[:3]
        targets = 0.5 * observation[7:10]
        # With a fixed supply, successively reduce outflow for each tank to fill.
        supply = 5.0 / 60000.0  # 5 L/min in m³/s
        desired_flows = supply - (0.09 / 180.0) * np.cumsum(targets - levels)
        # Maintain circulation and stay inside the flowmeter's 0–10 L/min span.
        desired_flows = np.clip(desired_flows, 1.0 / 60000.0, 9.0 / 60000.0)
        coefficients = [self.v12_coefficient, 0.0005, 0.0005]
        openings = desired_flows / (coefficients * np.sqrt(levels + 0.30))
        pump = np.sqrt((1.7 + 8.3 * (5.0 / 25.0) ** 2) / 10.0)
        return np.clip(np.r_[pump, openings], 0.0, 1.0).astype(np.float32)

    def observe(self, *, observation, action, reward, next_observation, terminated, truncated):
        opening = action[1]
        normalized_flow = next_observation[4]  # FT12, divided by 10 L/min
        if self.identify and opening > 0.01 and 0 < normalized_flow < 1:
            flow = normalized_flow * (10.0 / 60000.0)
            head = 0.30 + 0.5 * next_observation[0]
            estimate = flow / (opening * np.sqrt(head))
            self.v12_coefficient += 0.25 * (estimate - self.v12_coefficient)

    def metadata(self):
        return {
            "id": "valve_flow",
            "identify": self.identify,
            "v12_coefficient": float(self.v12_coefficient),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "protocol", choices=["shared_control", "cross_scene_generalization", "online_adaptation"]
    )
    parser.add_argument("--output", type=Path, help="Write the report and plots to a new or empty directory.")
    args = parser.parse_args()
    kind = args.protocol
    path = Path(__file__).with_name(f"{kind}.json")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if kind == "online_adaptation":
        policies = {
            "V12 固定系数": ValveFlowController(identify=False),
            "V12 在线辨识": ValveFlowController(),
        }
    else:
        policies = {"mean_starting_command": fit_fixed_openings(protocol["train"])}
    result = aiogym.evaluate(protocol=protocol, policies=policies, output=args.output)
    summary = result["adaptation_curve"] if kind == "online_adaptation" else result["summary"]
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
