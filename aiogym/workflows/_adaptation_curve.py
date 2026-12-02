"""Static plots of held-out control error at online adaptation checkpoints."""

from pathlib import Path
from textwrap import fill


def write_adaptation_curve(path, curve):
    """Render checkpoint scores in their physical units, keeping missing scores blank."""
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    installed = set(font_manager.get_font_names())
    cjk = next((name for name in (
        "PingFang SC", "Noto Sans CJK SC", "Arial Unicode MS", "Source Han Sans SC",
        "Microsoft YaHei", "Hiragino Sans GB", "WenQuanYi Zen Hei",
    ) if name in installed), None)

    def label(text, fallback):
        return fallback if not cjk and any("\u3400" <= ch <= "\u9fff" for ch in text) else text

    panels = curve["panels"]
    steps = curve["checkpoints"]
    devices, probes = curve["test_devices"], curve["probes_per_device"]
    scene = curve["scenario"]
    if cjk and scene == "three_tank":
        scene = "三水箱"
    title = f"{scene} · 在线适配" if cjk else f"{scene} · Online adaptation"
    detail = (
        f"{devices} 台测试设备，每台 {probes} 个独立评分工况 · 平均绝对误差越低越好"
        if cjk else f"{devices} test device(s), {probes} held-out case(s) per device · Lower MAE is better"
    )
    if any(None in values for panel in panels for values in panel["series"].values()):
        detail += " · 未完整评分处留空" if cjk else " · Gaps indicate incomplete scoring"

    colors = ("#007c84", "#bd582a", "#51559b", "#99720e", "#3878a7", "#9d557f")
    markers = ("o", "s", "^", "D", "v", "P", "X")
    lines = ("-", "--", "-.", ":")
    families = [cjk, "DejaVu Sans"] if cjk else ["DejaVu Sans"]
    with rc_context({"font.family": families, "text.parse_math": False}):
        figure = Figure(figsize=(8.4, 1.4 + 3.0 * len(panels)), layout="constrained")
        FigureCanvasAgg(figure)
        figure.get_layout_engine().set(w_pad=0.20, h_pad=0.14)
        axes = figure.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
        figure.suptitle(title, x=0.025, ha="left", size=19, color="#172f39")
        axes[0].set_title(detail, loc="left", size=10.5, color="#334c58", pad=14)
        for axis, panel in zip(axes, panels, strict=True):
            for i, (controller, scores) in enumerate(panel["series"].items()):
                axis.plot(steps, scores, marker=markers[i % len(markers)], markersize=6,
                          linewidth=2, color=colors[i % len(colors)],
                          linestyle=lines[i % len(lines)],
                          label=fill(label(controller, f"Controller {i + 1}"), 36))
            metric = label(panel["label"], "Mean absolute error")
            if cjk and metric == "Mean absolute tracking error":
                metric = "液位平均绝对误差" if curve["scenario"] in ("three_tank", "quadruple") else "平均绝对跟踪误差"
            unit = panel["unit"]
            axis.set_ylabel(f"{metric} ({unit})" if unit else metric, size=11, labelpad=9)
            axis.grid(axis="y", color="#e0e7ea", linewidth=0.8)
            axis.set_axisbelow(True)
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#bac8ce")
            axis.tick_params(colors="#334c58", length=0, pad=7)
            axis.ticklabel_format(axis="y", useOffset=False)
            axis.margins(x=0.035, y=0.16)
            if any(score is not None for values in panel["series"].values() for score in values):
                axis.set_ylim(bottom=max(0, axis.get_ylim()[0]))
            else:
                axis.set_yticks([])
                axis.text(0.5, 0.45, "无完整评分" if cjk else "No complete scores",
                          ha="center", va="center", transform=axis.transAxes, color="#526976")
            axis.legend(frameon=False, fontsize=10, loc="best")
        # Show actual budgets when they fit, without collapsing irregularly spaced checkpoints.
        if len(steps) <= 8 and all(b - a >= steps[-1] / 22 for a, b in zip(steps, steps[1:])):
            axes[-1].set_xticks(steps)
        else:
            axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        if len(steps) > 1:
            padding = (steps[-1] - steps[0]) * 0.035
            axes[-1].set_xlim(steps[0] - padding, steps[-1] + padding)
        axes[-1].set_xlabel("设备交互步数" if cjk else "Device interaction steps", size=12, labelpad=9)
        with Path(path).open("xb") as stream:
            figure.savefig(stream, format="png", dpi=165)
