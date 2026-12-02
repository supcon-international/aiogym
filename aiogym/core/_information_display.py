"""Presentation for information snapshots, without changing their data layout."""

from __future__ import annotations

from html import escape
from io import StringIO
import json

from rich.cells import cell_len
from rich.console import Console, Group
from rich.table import Table
from rich.text import Text


def _display_value(value):
    if value is None:
        return "Not provided"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _table_data(value):
    if isinstance(value, dict):
        if value and all(isinstance(row, dict) for row in value.values()):
            rows = [{"name": name, **row} for name, row in value.items()]
        else:
            rows = [{"field": name, "value": item} for name, item in value.items()]
    else:
        rows = list(value)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    if "default" in columns and all(row.get("value") == row.get("default") for row in rows):
        columns = [key for key in columns if key != "value"]
    return columns, [[_display_value(row.get(key)) for key in columns] for row in rows]


def _text_table(columns, rows):
    table = Table(box=None, padding=(0, 1), pad_edge=False)
    for key in columns:
        table.add_column(Text(key.upper()), overflow="fold")
    for row in rows:
        table.add_row(*(Text(value, overflow="fold") for value in row))
    return table


def _text_information(value, width, *, sections=False):
    if sections:
        parts = []
        for name, section in value.items():
            parts.extend((Text(name.replace("_", " ").title()), _text_information(section, width), Text("")))
        return Group(*parts)
    if value is None:
        return Text("Not provided")
    if not value:
        return Text("None")
    if isinstance(value, (list, tuple)) and isinstance(value[0], str):
        return Text("\n".join(value))
    columns, rows = _table_data(value)
    # Keep useful space per column; crowded metadata is easier to read as records.
    minimum_width = sum(
        max(cell_len(key), min(24, max(cell_len(word) for row in rows for word in row[i].split() or [""])))
        for i, key in enumerate(columns)
    ) + 2 * (len(columns) - 1)
    if minimum_width <= width or len(columns) <= 2:
        return _text_table(columns, rows)
    parts = []
    for row in rows:
        parts.extend((Text(row[0]), _text_table(("field", "value"), list(zip(columns[1:], row[1:]))), Text("")))
    return Group(*parts)


def format_information(value, *, sections=False):
    """Render plain text at the current console width, including captured stdout."""
    stream = StringIO()
    console = Console(file=stream, color_system=None, force_terminal=False, force_jupyter=False)
    console.print(_text_information(value, console.width, sections=sections))
    return "\n".join(line.rstrip() for line in stream.getvalue().splitlines()).rstrip()


def _html_information(value, *, sections=False):
    if sections:
        return "".join(
            f"<h3>{escape(name.replace('_', ' ').title())}</h3>{_html_information(section)}"
            for name, section in value.items()
        )
    if value is None:
        return "<p>Not provided</p>"
    if not value:
        return "<p>None</p>"
    columns, rows = _table_data(value)
    cell_style = "text-align:left;vertical-align:top;white-space:pre-wrap;overflow-wrap:anywhere;padding:6px 10px;border-bottom:1px solid #8884"
    widths = [max(len(key), 24 if key == "description" else 14) for key in columns]
    headings = "".join(
        f'<th scope="col" style="{cell_style};width:{width / sum(widths):.2%}">{escape(key.upper())}</th>'
        for key, width in zip(columns, widths)
    )
    body = "".join(
        "<tr>" + "".join(f'<td style="{cell_style}">{escape(item)}</td>' for item in row) + "</tr>"
        for row in rows
    )
    return (
        '<div style="max-width:100%;overflow-x:auto">'
        f'<table style="border-collapse:collapse;width:100%;min-width:{sum(widths)}ch;table-layout:fixed">'
        f"<thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table></div>"
    )


class _InformationDisplay:
    _sections = False

    def __repr__(self):
        return format_information(self, sections=self._sections)

    def _repr_pretty_(self, printer, cycle):
        printer.text("..." if cycle else repr(self))

    def _repr_html_(self):
        return _html_information(self, sections=self._sections)


class InformationDict(_InformationDisplay, dict):
    """A dict snapshot with text and notebook presentations."""

    def __init__(self, value=(), *, sections=False):
        super().__init__(value)
        self._sections = sections


class InformationRows(_InformationDisplay, tuple):
    """A tuple of information rows with text and notebook presentations."""
