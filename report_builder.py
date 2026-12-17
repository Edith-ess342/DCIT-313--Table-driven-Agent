"""
report_builder.py - turns the experiment results into the project report.

    report_template.md + results/ + tables/ --> REPORT.md --> HTML --> report.pdf

The template holds the text of the report. Wherever a measured number belongs it holds a
placeholder instead, and this module replaces it with the value from the results files. A number
in the report can therefore never be mistyped or go out of date. An unknown placeholder stops the
build with an error instead of leaving a gap.

Placeholders:
    {{e1_summary[agent=random].score:.1f}}  one cell of results/e1_summary.csv (filters split by ;)
    {{summary:a.b}}                         one value of results/summary.json
    {{config:blackout_penalty}}             one setting of HomeConfig
    {{table:e1}}                            a whole table, see TABLES below
    {{sample_rows}} {{action_counts}} {{agreement}}   facts about the lookup tables

The PDF is printed by an installed browser (Edge or Chrome) without opening a window, or by
LibreOffice when there is no browser.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import table_generator as tg
from home_env import ACTIONS, HomeConfig

TEMPLATE = Path("report_template.md")
REPORT_MD = Path("REPORT.md")
REPORT_PDF = Path("report.pdf")
RESULTS_DIR = Path("results")
TABLES_DIR = Path("tables")
PDF_TIMEOUT_SECONDS = 120

# States shown as examples in the report: one for each rule, in priority order.
SAMPLE_STATES: tuple[tg.State, ...] = (
    ("HIGH", "NONE", "HIGH", "PEAK", "OUTAGE"),
    ("HALF", "STRONG", "MEDIUM", "OFF_PEAK", "ON"),
    ("FULL", "STRONG", "MEDIUM", "PEAK", "ON"),
    ("FULL", "NONE", "HIGH", "PEAK", "ON"),
    ("LOW", "NONE", "LOW", "OFF_PEAK", "ON"),
    ("HIGH", "NONE", "HIGH", "PEAK", "ON"),
)


# ---------------------------------------------------------------------------------------------
# Formatting values
# ---------------------------------------------------------------------------------------------


def format_size(value: str) -> str:
    """Bytes in a readable unit, e.g. 3497040 -> 3.5 MB."""
    size = float(value)
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "bytes" else f"{size:.0f} bytes"
        size /= 1000
    raise AssertionError("unreachable")


def format_time(value: str) -> str:
    """Seconds in a readable unit, e.g. 7200 -> 2.0 hours."""
    seconds = float(value)
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.0f} minutes"
    return f"{seconds / 3600:.0f} hours"


def format_scientific(value: str) -> str:
    """Huge numbers as powers of ten, e.g. 1.79e+108 -> 1.8 x 10^108."""
    mantissa, exponent = f"{float(value):.1e}".split("e")
    return f"{mantissa} × 10<sup>{int(exponent)}</sup>"


NAMED_FORMATS: dict[str, Callable[[str], str]] = {
    "size": format_size,
    "time": format_time,
    "sci": format_scientific,
    "int": lambda value: f"{int(value):,}",
    "percent": lambda value: f"{float(value) * 100:.0f}%",
}


def format_value(value: str, spec: Optional[str]) -> str:
    """Format a CSV cell with a named format, a Python number format, or not at all."""
    if not spec:
        return value
    if spec in NAMED_FORMATS:
        return NAMED_FORMATS[spec](value)
    return format(float(value), spec)


# ---------------------------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------------------------


def read_rows(name: str) -> list[dict[str, str]]:
    """Read results/<name>.csv."""
    with (RESULTS_DIR / f"{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def lookup_cell(name: str, filters: str, column: str) -> str:
    """Return one cell; the filters must match exactly one row."""
    wanted = dict(part.split("=", 1) for part in filters.split(";"))
    matches = [row for row in read_rows(name) if all(row[key] == value for key, value in wanted.items())]
    if len(matches) != 1:
        raise ValueError(f"{name}[{filters}] matches {len(matches)} rows, expected exactly 1")
    return matches[0][column]


def lookup_summary(path: str) -> Any:
    """Return one value of summary.json; `path` is written like a.b.c."""
    value = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    for key in path.split("."):
        value = value[key]
    return value


# ---------------------------------------------------------------------------------------------
# Building Markdown tables
# ---------------------------------------------------------------------------------------------

Column = tuple[str, str, Optional[str]]  # (CSV column, heading, format)
MONEY: Column = ("money_saved", "Money saved", ".1f")
BLACKOUTS: Column = ("blackout_hours", "Blackout hours", ".2f")
SCORE: Column = ("score", "Score", ".1f")

# table name -> (CSV file, columns to show)
TABLES: dict[str, tuple[str, Sequence[Column]]] = {
    "e1": ("e1_summary", (("agent", "Agent", None), MONEY, BLACKOUTS, SCORE)),
    "e2": (
        "e2_edge_cases",
        (("scenario", "Scenario", None), ("agent", "Agent", None), ("hours", "Hours", None),
         MONEY, ("blackout_hours", "Blackout hours", None), SCORE),
    ),
    "e4": (
        "e4_unseen_value",
        (("agent", "Agent", None), ("case", "Case", None), ("table_misses", "Misses", None),
         ("grid_cost", "Grid cost", ".1f"), ("blackout_hours", "Blackout hours", None), SCORE),
    ),
    "e5": (
        "e5_stuck_sensor",
        (("agent", "Agent", None), ("sensor", "Sensor", None), MONEY, BLACKOUTS, SCORE),
    ),
    "e7_houses": (
        "e7_houses",
        (("houses", "Houses", None), ("table_rows", "Table rows", "int"),
         ("joint_actions", "Joint actions", "int"), ("generation_seconds", "Time to build", "time"),
         ("json_bytes", "File size", "size"), ("source", "Source", None)),
    ),
    "e7_sequences": (
        "e7_percept_sequences",
        (("hours", "Hours of history", None), ("table_rows", "Table rows", "sci")),
    ),
    "e8": ("e8_summary", (("agent", "Agent", None), MONEY, BLACKOUTS, SCORE)),
}


def markdown_table(headings: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Build a Markdown table from headings and rows of text."""
    lines = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def results_table(name: str) -> str:
    """Build one of the TABLES from its CSV file."""
    source, columns = TABLES[name]
    rows = [[format_value(row[key], spec) for key, _, spec in columns] for row in read_rows(source)]
    return markdown_table([heading for _, heading, _ in columns], rows)


def sample_rows() -> str:
    """Show the same states in both full tables."""
    rules, search = (tg.load_table(TABLES_DIR / f"{n}.json") for n in ("rule_based", "offline_search"))
    rows = [[", ".join(state), rules[state], search[state]] for state in SAMPLE_STATES]
    return markdown_table(["State (battery, solar, demand, tariff, grid)", "rule_based", "offline_search"], rows)


def action_counts() -> str:
    """Show how many of the 180 states lead to each action in both full tables."""
    counts = [
        Counter(tg.load_table(TABLES_DIR / f"{name}.json").values())
        for name in ("rule_based", "offline_search")
    ]
    rows = [[action, *(str(count[action]) for count in counts)] for action in ACTIONS]
    return markdown_table(["Action", "rule_based", "offline_search"], rows)


def agreement() -> str:
    """Number of states on which the two full tables agree."""
    rules, search = (tg.load_table(TABLES_DIR / f"{n}.json") for n in ("rule_based", "offline_search"))
    return str(tg.compare_tables(rules, search))


# ---------------------------------------------------------------------------------------------
# Template -> REPORT.md
# ---------------------------------------------------------------------------------------------

PLACEHOLDER = re.compile(r"\{\{(.+?)\}\}")
CELL = re.compile(r"(\w+)\[(.+)\]\.(\w+)(?::(.+))?")


def resolve(placeholder: str) -> str:
    """Return the text that replaces one placeholder (written without its braces)."""
    simple = {"sample_rows": sample_rows, "action_counts": action_counts, "agreement": agreement}
    if placeholder in simple:
        return simple[placeholder]()
    cell = CELL.fullmatch(placeholder)
    if cell:
        name, filters, column, spec = cell.groups()
        return format_value(lookup_cell(name, filters, column), spec)
    kind, _, argument = placeholder.partition(":")
    if kind == "table":
        return results_table(argument)
    if kind == "summary":
        return str(lookup_summary(argument))
    if kind == "config":
        return f"{getattr(HomeConfig(), argument):g}"
    raise ValueError(f"unknown placeholder {{{{{placeholder}}}}}")


def render_markdown(template: str) -> str:
    """Replace every placeholder in the template text."""
    return PLACEHOLDER.sub(lambda match: resolve(match.group(1)), template)


# ---------------------------------------------------------------------------------------------
# REPORT.md -> HTML -> PDF
# ---------------------------------------------------------------------------------------------

PRINT_CSS = """
@page { size: A4; margin: 20mm 18mm; @bottom-center { content: counter(page); font: 9pt sans-serif; } }
body { font: 10.5pt/1.45 Calibri, Carlito, "Segoe UI", Arial, sans-serif; color: #222; }
h1 { font-size: 21pt; line-height: 1.2; color: #0B3C5D; margin: 0 0 6pt; }
h2 { font-size: 15pt; color: #0B3C5D; border-bottom: 1pt solid #BBB; margin-top: 20pt; }
h3 { font-size: 12pt; margin-bottom: 4pt; }
h2, h3 { break-after: avoid; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 8pt 0; }
th, td { border: 0.5pt solid #BBB; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #E8EEF3; }
tr, img, pre { break-inside: avoid; }
img { width: 100%; }
p:has(img) { break-after: avoid; margin-bottom: 0; }
code { font: 8.5pt Consolas, monospace; background: #F3F3F3; overflow-wrap: anywhere; }
pre { background: #F3F3F3; padding: 6pt; white-space: pre-wrap; }
"""


def build_html(report: str) -> str:
    """Convert the report to one self-contained HTML page with the images embedded."""
    import markdown  # imported here so the rest works without the package

    body = markdown.markdown(report, extensions=["tables", "fenced_code", "sane_lists"])

    def embed(match: re.Match[str]) -> str:
        data = base64.b64encode(Path(match.group(1)).read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{data}"'

    body = re.sub(r'src="([^"]+\.png)"', embed, body)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Smart Solar Home Battery '
        f"Manager</title><style>{PRINT_CSS}</style></head><body>{body}</body></html>"
    )


def find_program(names: Sequence[str], windows_paths: Sequence[str]) -> Optional[str]:
    """Find a program on the PATH or in the usual Windows install folders."""
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        for relative in windows_paths:
            candidate = Path(os.environ.get(variable, "")) / relative
            if candidate.is_file():
                return str(candidate)
    return None


def html_to_pdf(html: str, output: Path) -> str:
    """Print the HTML to a PDF file. Returns the program used.

    Raises:
        RuntimeError: if no suitable program is installed or it produced no file.
    """
    browser = find_program(
        ("msedge", "microsoft-edge", "google-chrome", "chromium", "chrome"),
        (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"),
    )
    office = find_program(("soffice",), (r"LibreOffice\program\soffice.exe",))
    if not browser and not office:
        raise RuntimeError("Install Microsoft Edge, Google Chrome or LibreOffice to create the PDF.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page, pdf = Path(folder) / "report.html", Path(folder) / "report.pdf"
        page.write_text(html, encoding="utf-8")
        if browser:
            command = [
                browser,
                "--headless",
                "--disable-gpu",
                "--no-first-run",
                f"--user-data-dir={Path(folder) / 'profile'}",  # leaves the user's own browser alone
                "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}",
                page.as_uri(),
            ]
        else:
            command = [office, "--headless", "--convert-to", "pdf", "--outdir", folder, str(page)]
        subprocess.run(command, capture_output=True, timeout=PDF_TIMEOUT_SECONDS, check=False)
        if not pdf.is_file():
            raise RuntimeError(f"{command[0]} did not create a PDF.")
        try:
            shutil.copyfile(pdf, output)
        except PermissionError:
            raise RuntimeError(f"Cannot write {output}. Close it in your PDF reader and try again.") from None
    return Path(command[0]).stem


def build(template: Path = TEMPLATE, report: Path = REPORT_MD, pdf: Path = REPORT_PDF) -> None:
    """Build REPORT.md and report.pdf and say what was written."""
    text = render_markdown(template.read_text(encoding="utf-8"))
    report.write_text(text, encoding="utf-8")
    print(f"Wrote {report}")
    program = html_to_pdf(build_html(text), pdf)
    print(f"Wrote {pdf} ({pdf.stat().st_size / 1000:.0f} KB, printed with {program})")
