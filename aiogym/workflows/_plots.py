"""Matplotlib figures for evaluation results and learning curves."""

from __future__ import annotations

from io import StringIO
from textwrap import fill
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import _integer_field, _validation_rows


def plot_training_curve(
    curve: Mapping[str, Any] | str | Path,
    *,
    output: str | Path,
    evaluation_history: Mapping[str, Any] | str | Path | None = None,
) -> Path:
    """Plot fixed-case validation using task-owned success metrics."""
    payload = _load_curve(curve)
    initial = _integer_field(payload, "initial_steps", minimum=0)
    actual = _integer_field(payload, "actual_steps", minimum=1)
    if actual <= initial:
        raise ValueError("training curve actual_steps must exceed initial_steps")
    history = None if evaluation_history is None else _load_curve(evaluation_history)
    rows = [] if history is None else _validation_rows(history, payload)
    target = Path(output)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        _svg(_training_figure(payload, history, rows)),
        encoding="utf-8",
    )
    return target


def _load_curve(curve: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(curve, Mapping):
        return dict(curve)
    path = Path(curve)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("training curve JSON must contain an object")
    return payload


def _svg(figure):
    """Serialize without pyplot's global figure registry or an interactive backend."""
    from matplotlib import rc_context

    with rc_context({"svg.fonttype": "none"}):
        output = StringIO()
        figure.savefig(output, format="svg", bbox_inches="tight")
    return output.getvalue()


def _training_figure(curve, history, rows):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 7))
    axes = figure.subplots(2, 1, sharex=True)
    figure.subplots_adjust(top=0.76, bottom=0.15, hspace=0.45)
    figure.suptitle("Validation learning curve", fontsize=18, x=0.08, ha="left")
    description = (
        "No validation data. Enable evaluation_env and evaluate_every during training."
        if history is None
        else f"{len(history['seeds'])} fixed validation cases | {len(rows)} evaluations | "
        f"selected best: {history['best_step']:,} steps"
    )
    criterion = (
        history["success_criterion"]
        if history is not None
        else "Defined by the task's episode metrics."
    )
    figure.text(0.08, 0.92, description, fontsize=11)
    figure.text(0.08, 0.87, fill(criterion, 110), fontsize=11, va="top")
    for axis, series, title in zip(
        axes,
        (
            (("mean_return", "Mean return"), ("p10_return", "P10 return")),
            (
                ("safe_completion", "Safe completion"),
                ("control_success", "Control success"),
            ),
        ),
        (
            "Fixed-validation episode return",
            "Fixed-validation safety and control success",
        ),
    ):
        for key, label in series:
            axis.plot(
                [row["step"] for row in rows],
                [row[key] for row in rows],
                marker="o",
                markersize=3,
                label=label,
                gid=key,
            )
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xlim(curve["initial_steps"], curve["actual_steps"])
        axis.grid(alpha=0.2)
        axis.legend(loc="best", fontsize=10)
        if history is not None:
            axis.axvline(history["best_step"], color="0.5", linestyle=":", linewidth=1)
    axes[0].set_yscale("symlog", linthresh=1)
    axes[0].set_ylabel("Episode return (symlog)")
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Cases [%]")
    axes[1].set_xlabel("Training environment steps")
    figure.text(
        0.08,
        0.035,
        "P10 is the lower case-return percentile, not a confidence interval.",
        fontsize=10,
    )
    return figure


def render_trajectory_svg(result, *, title=None):
    return _svg(_comparison_figure(result, title=title))


def _comparison_figure(result, *, title=None):
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    labels = tuple(result["evaluations"])
    schema = result["trajectory_schema"]
    episodes = {
        label: {row["seed"]: row for row in result["evaluations"][label]["episodes"]}
        for label in labels
    }
    trajectories = {
        label: episodes[label][result["trajectory_seed"]]["trajectory"]
        for label in labels
    }
    first = trajectories[labels[0]]
    baseline = next(
        (
            label
            for label in labels
            if result["evaluations"][label]["policy"].get("id") == "pid"
        ),
        labels[0],
    )
    paired_labels = [label for label in labels if label != baseline]
    terminal = all(
        "terminal_quality_cost" in row["metrics"]
        for cases in episodes.values()
        for row in cases.values()
    )
    cost = "terminal_quality_cost" if terminal else "tracking_ise"
    temperature_indices = [
        i for i, row in enumerate(schema["output"]) if row["unit"] == "degC"
    ]
    temperature_limits = None
    if temperature_indices:
        values = np.concatenate(
            [
                np.asarray(t["output"])[:, temperature_indices].ravel()
                for t in trajectories.values()
            ]
            + [np.asarray(first["reference"])[:, temperature_indices].ravel()]
        )
        low, high = float(values.min()), float(values.max())
        padding = max(high - low, abs(low) * 0.01, 1e-6) * 0.05
        temperature_limits = low - padding, high + padding
    outputs = [("output", i, row) for i, row in enumerate(schema["output"])]
    actions = [("applied_action", i, row) for i, row in enumerate(schema["action"])]
    disturbances = [
        ("disturbance", name, {"name": name})
        for name in schema["disturbance_names"]
        if np.ptp([row[name] for row in first["disturbance"]]) > 1e-12
    ]
    groups = [disturbances[i : i + 3] for i in range(0, len(disturbances), 3)]
    if result["environment"]["scenario"] == "cascade":
        groups.extend((outputs[:3], outputs[3:], actions[:4], actions[4:]))
    elif (len(outputs), len(actions)) == (3, 4) or len(outputs) == 1:
        groups.extend((outputs, actions))
    elif disturbances:
        for panels in (outputs, actions):
            groups.extend(panels[i : i + 3] for i in range(0, len(panels), 3))
    else:
        groups.extend(
            outputs[i : i + 1] + actions[i : i + 1]
            for i in range(max(len(outputs), len(actions)))
        )
    endpoints = [
        (
            f"endpoint_{row['name']}_error",
            f"Endpoint {row['name'].replace('_', ' ')} error [{row['unit']}] (median)",
        )
        for row in schema["output"]
        if terminal
        and all(
            f"endpoint_{row['name']}_error" in case["metrics"]
            for cases in episodes.values()
            for case in cases.values()
        )
    ]
    heights = [2.3] * len(groups) + [1.4 + 0.25 * len(endpoints)]
    if paired_labels:
        heights.append(1.4 + 0.3 * len(paired_labels))
    height = sum(heights) + 2
    figure = Figure(figsize=(16, height))
    grid = figure.add_gridspec(
        len(heights),
        1,
        height_ratios=heights,
        left=0.07,
        right=0.97,
        top=1 - 1.6 / height,
        bottom=0.09,
        hspace=0.8,
    )
    environment = result["environment"]
    heading = (
        title
        or f"{environment['scenario']} / {environment['benchmark'] or environment['reward']} {'comparison' if paired_labels else 'evaluation'}"
    )
    figure.suptitle(heading.upper(), x=0.07, ha="left", fontsize=20)
    detail = f"trajectory seed: {result['trajectory_seed']}; evaluation cases: {len(result['seeds'])}; baseline: {baseline if paired_labels else 'single policy'}"
    if result.get("max_steps") is not None:
        detail += (
            f"; step-limited: max_steps={result['max_steps']} (diagnostic comparison)"
        )
    figure.text(0.07, 1 - 0.65 / height, detail, fontsize=10)
    colors = {label: f"C{i % 10}" for i, label in enumerate(labels)}
    for row_index, group in enumerate(groups):
        row_grid = grid[row_index].subgridspec(1, len(group), wspace=0.35)
        for column, (field, index, spec) in enumerate(group):
            axis = figure.add_subplot(row_grid[column])
            caption = {
                "output": "Output",
                "applied_action": "Applied action",
                "disturbance": "Disturbance",
            }[field]
            unit = f" [{spec['unit']}]" if "unit" in spec else ""
            axis.set_title(f"{caption}: {spec['name']}{unit}", loc="left", fontsize=10)
            axis.set_xlabel(f"time [{schema['time_unit']}]", fontsize=9)
            if field == "disturbance":
                values = [row[index] for row in first[field]]
                axis.plot(first["physical_time"], values, color="0.4")
                if np.isin(values, (0, 1)).all():
                    axis.set_ylim(0, 1)
            else:
                for label, trajectory in trajectories.items():
                    axis.plot(
                        trajectory["physical_time"],
                        np.asarray(trajectory[field])[:, index],
                        color=colors[label],
                        label=label,
                    )
                if field == "output":
                    axis.plot(
                        first["physical_time"],
                        np.asarray(first["reference"])[:, index],
                        color="0.15",
                        linestyle="--",
                        label="reference",
                    )
                if field == "applied_action" or "level" in spec["name"]:
                    if "low" in spec and "high" in spec:
                        axis.set_ylim(spec["low"], spec["high"])
                elif index in temperature_indices:
                    axis.set_ylim(*temperature_limits)
            axis.set_xlim(left=0)
            axis.grid(alpha=0.2)
            axis.tick_params(labelsize=8)
    legend_axis = next(
        axis for axis in figure.axes if axis.get_legend_handles_labels()[0]
    )
    figure.legend(
        *legend_axis.get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.97, 1 - 0.95 / height),
        ncols=min(5, len(labels) + 1),
        frameon=False,
    )
    summary = figure.add_subplot(grid[len(groups)])
    summary.set_gid("summary")
    summary.axis("off")
    summary.set_title("Absolute performance", loc="left", fontsize=13)
    metric_rows = [
        ("safe_completion", "Safe full-horizon completion"),
        (
            "control_success",
            "Endpoint quality success"
            if terminal
            else "Control success (task criterion)",
        ),
        ("mean_return", "Mean return (higher is better)"),
        *endpoints,
    ]
    cells = []
    for key, caption in metric_rows:
        values = []
        for label in labels:
            cases = list(episodes[label].values())
            if key == "mean_return":
                display = f"{result['evaluations'][label]['aggregate']['episode_return']['mean']:.4g}"
            elif key.startswith("endpoint_"):
                errors = [
                    case["metrics"][key]
                    for case in cases
                    if case["metrics"]["safe_completion"]
                ]
                display = f"{np.median(errors):.4g}" if errors else "N/A"
            elif all(key in case["metrics"] for case in cases):
                count = sum(case["metrics"][key] for case in cases)
                display = f"{count / len(cases):.0%} ({int(count)}/{len(cases)})"
            else:
                display = "N/A"
            values.append(display)
        cells.append([caption, *values])
    table = summary.table(
        cellText=cells,
        colLabels=["Metric", *labels],
        cellLoc="center",
        colWidths=[0.4] + [0.6 / len(labels)] * len(labels),
        loc="upper center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.7)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#e5e7eb")
        if row == 0:
            cell.set_facecolor("#edf2f7")
        if column == 0:
            cell.get_text().set_ha("left")
    if paired_labels:
        axis = figure.add_subplot(grid[-1])
        axis.set_gid("paired-cost")
        axis.set_title(
            f"Paired {'terminal quality' if terminal else 'tracking'} cost vs {baseline.upper() if baseline == 'pid' else baseline}",
            loc="left",
            fontsize=13,
        )
        axis.set_xscale("symlog", linthresh=1, linscale=0.5, base=2)
        axis.axvline(1, color="0.4", linestyle="--", linewidth=1)
        ticks = []
        for position, label in enumerate(paired_labels, 1):
            pairs = []
            for seed in result["seeds"]:
                candidate, reference = (
                    episodes[label][seed]["metrics"],
                    episodes[baseline][seed]["metrics"],
                )
                if (
                    candidate.get("safe_completion") == 1
                    and reference.get("safe_completion") == 1
                    and cost in candidate
                    and cost in reference
                    and reference[cost] != 0
                ):
                    pairs.append((seed, candidate[cost] / reference[cost]))
            ticks.append(f"{label} ({len(pairs)}/{len(result['seeds'])} valid pairs)")
            if pairs:
                values = np.asarray([value for _, value in pairs])
                artists = axis.boxplot(
                    values,
                    positions=[position],
                    orientation="horizontal",
                    widths=0.4,
                    manage_ticks=False,
                    patch_artist=True,
                )
                for box in artists["boxes"]:
                    box.set_facecolor(colors[label])
                    box.set_alpha(0.25)
                artists["medians"][0].set_gid(f"median-{label}")
                worst = int(np.argmax(values))
                axis.plot(
                    values[worst], position, "o", color=colors[label], fillstyle="none"
                )
                axis.annotate(
                    f"seed {pairs[worst][0]}: {values[worst]:.4g}×",
                    (values[worst], position),
                    xytext=(8, 8),
                    textcoords="offset points",
                    fontsize=9,
                )
            else:
                axis.text(
                    0.03,
                    position,
                    "N/A — no comparable pairs",
                    transform=axis.get_yaxis_transform(),
                    fontsize=10,
                )
        axis.set_yticks(range(1, len(paired_labels) + 1), ticks)
        axis.set_ylim(len(paired_labels) + 0.6, 0.4)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.4g}×"))
        axis.set_xlabel("Relative terminal cost" if terminal else "Relative ISE")
        axis.grid(axis="x", alpha=0.2)
    criterion = result.get(
        "success_criterion", result["evaluations"][labels[0]]["success_criterion"]
    )
    footer = criterion + (
        " Endpoint error medians use safe complete batches." if terminal else ""
    )
    if paired_labels:
        footer += " Paired costs: safe complete pairs with nonzero baseline cost. Lower is better; 1× = baseline."
    figure.text(0.07, 0.015, fill(footer, 145), fontsize=10)
    return figure
