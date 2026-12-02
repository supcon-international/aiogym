"""Render controller comparisons without a browser or JavaScript."""

from html import escape
from pathlib import Path
from textwrap import fill


def _number(value, *, signed=False, digits=3):
    if value is None:
        return ""
    if signed and value != 0:
        return f"{value:+.{digits}f}"
    return f"{value:.{digits}f}"


def _rate(value):
    return "" if value is None else f"{value:.1%}"


def _label(value):
    return escape(str(value)).replace("\n", " ").replace("|", r"\|")


def _ordered_cells(values):
    return " / ".join(values) if any(values) else ""


def _markdown(panels, title, note):
    lines = [f"# {_label(title)}", ""]
    if note:
        lines.extend([note, ""])
    groups = {}
    for panel in panels:
        controllers = frozenset(row["controller"] for row in panel["rows"])
        key = (panel["metric"], panel["reference"], controllers)
        groups.setdefault(key, []).append(panel)
    for (metric, ref, _), cohort in groups.items():
        names = [_label(p.get("short_name", p["name"])) for p in cohort]
        combined = len(cohort) > 1
        lines.extend([f"## {'各工况对照' if combined else _label(cohort[0]['name'])}", ""])
        if combined:
            lines.extend([f"- {_label(p['name'])}" for p in cohort])
            ordered_fields = "安全完成率和冻结改善" if metric == "mae_mm" else "安全完成率"
            lines.extend(["", f"{ordered_fields}按 {' / '.join(names)} 的顺序列出。", ""])
        reference = _label(ref)
        if metric == "mae_mm":
            lines.extend([f"误差差值取控制器减 {reference}，正值表示平均绝对误差更大。", ""])
        else:
            lines.extend([f"成功率差值取控制器减 {reference}，正值表示控制成功率更高。", ""])
        headers = ["控制器", "安全完成率"]
        for name in names:
            prefix = name + " " if combined else ""
            if metric == "mae_mm":
                headers.extend([prefix + "平均绝对误差 (mm)", prefix + "误差差值 (mm)"])
            else:
                headers.extend([prefix + "控制成功率", prefix + "成功率差值 (百分点)"])
        if metric == "mae_mm":
            headers.append("较自身冻结版改善 (mm)")
        lines.extend(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] + ["---:"] * (len(headers) - 1)) + " |"])
        lookup = [{row["controller"]: row for row in panel["rows"]} for panel in cohort]
        for controller in lookup[0]:
            rows = [by_controller[controller] for by_controller in lookup]
            cells = [_label(controller), _ordered_cells([_rate(row["safe_completion"]) for row in rows])]
            for row in rows:
                score = _number(row["error_mm"], digits=4) if metric == "mae_mm" else _rate(row["control_success"])
                cells.extend([score, _number(row["gap"], signed=True, digits=4 if metric == "mae_mm" else 3)])
            if metric == "mae_mm":
                cells.append(_ordered_cells([_number(row["frozen_gain_mm"], signed=True, digits=4) for row in rows]))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["![控制器差距图](comparison.png)", ""])
    return "\n".join(lines)


def _gap_limits(panels):
    """Keep panels with the same physical unit on the same axis scale."""
    scales = {}
    for panel in panels:
        gaps = scales.setdefault(panel["metric"], [0.0])
        gaps.extend(row["gap"] for row in panel["rows"] if row["gap"] is not None)
    limits = {}
    for metric, values in scales.items():
        low, high = min(values), max(values)
        span = high - low
        if span == 0:
            limits[metric] = (-1.0, 1.0)
        else:
            limits[metric] = (low - span * (0.22 if low < 0 else 0.035),
                              high + span * (0.22 if high > 0 else 0.035))
    return limits


def _figure(panels, title):
    from matplotlib import font_manager, rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    available = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((name for name in ("PingFang SC", "Noto Sans CJK SC", "Arial Unicode MS",
                                 "Source Han Sans SC", "Microsoft YaHei", "Hiragino Sans GB",
                                 "WenQuanYi Zen Hei") if name in available), None)
    families = ["DejaVu Sans"] if cjk is None else [cjk, "DejaVu Sans"]
    def chart_label(value, fallback):
        if cjk is None and any("\u3400" <= char <= "\u9fff" for char in value):
            return fallback
        return value

    heights = [1.5 + 0.38 * len(panel["rows"]) for panel in panels]
    limits = _gap_limits(panels)
    with rc_context({"font.family": families, "text.parse_math": False}):
        figure = Figure(figsize=(9, 0.8 + sum(heights)), layout="constrained", facecolor="white")
        FigureCanvasAgg(figure)
        figure.get_layout_engine().set(h_pad=0.12, w_pad=0.20)
        axes = figure.subplots(len(panels), 1, squeeze=False,
                               gridspec_kw={"height_ratios": heights})[:, 0]
        figure.suptitle(fill(chart_label(title, "Controller comparison"), 70),
                        ha="left", x=0.025, fontsize=18, color="#172f39")
        for cohort_index, (panel, axis) in enumerate(zip(panels, axes, strict=True), start=1):
            rows = panel["rows"]
            panel_name = chart_label(panel["name"], f"Cohort {cohort_index}")
            axis.set_title(fill(panel_name, 75), loc="left", fontsize=13, pad=9, color="#243f4a")
            labels = [chart_label(row["controller"], f"Controller {i}")
                      for i, row in enumerate(rows, start=1)]
            axis.set_yticks(range(len(rows)), [fill(label, 30) for label in labels])
            axis.set_ylim(len(rows) - 0.45, -0.55)
            axis.set_xlim(*limits[panel["metric"]])
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            axis.set_axisbelow(True)
            axis.grid(axis="x", linewidth=0.7, color="#e4eaed")
            axis.axvline(0, linewidth=1.3, color="#526976")
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#bdcbd1")
            axis.tick_params(axis="both", length=0, labelsize=10, pad=7, colors="#334c58")
            for index, row in enumerate(rows):
                gap = row["gap"]
                if gap is None:
                    continue
                reference = row["controller"] == panel["reference"]
                color = "#677b85" if reference else "#007c84"
                axis.plot([0, gap], [index, index], linewidth=3, color=color,
                          solid_capstyle="round", zorder=3)
                axis.plot(gap, index, marker="o", markersize=6, color=color, zorder=4)
                left = gap < 0 or (gap == 0 and limits[panel["metric"]][1] < abs(limits[panel["metric"]][0]))
                axis.annotate(_number(gap, signed=True, digits=4 if panel["metric"] == "mae_mm" else 3), (gap, index),
                              xytext=(-9 if left else 9, 0), textcoords="offset points",
                              va="center", ha="right" if left else "left",
                              fontsize=11, color=color)
            reference = next(label for row, label in zip(rows, labels, strict=True)
                             if row["controller"] == panel["reference"])
            if panel["metric"] == "mae_mm":
                caption = (f"相对 {reference} 的误差差值 (mm)    ·    正值表示误差更大"
                           if cjk else f"MAE minus {reference} (mm)    ·    Positive = larger error")
            else:
                caption = (f"相对 {reference} 的成功率差值 (百分点)    ·    正值表示成功率更高"
                           if cjk else f"Success rate minus {reference} (pp)    ·    Positive = higher rate")
            axis.set_xlabel(caption, fontsize=10, labelpad=9, color="#334c58")
    return figure


def write_comparison(directory, panels, *, title, note=None):
    """Write a Markdown table and a static gap chart in an existing output directory."""
    directory = Path(directory)
    with (directory / "comparison.png").open("xb") as image:
        _figure(panels, title).savefig(image, format="png", dpi=165)
    with (directory / "comparison.md").open("x", encoding="utf-8") as table:
        table.write(_markdown(panels, title, note))
