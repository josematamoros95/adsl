"""Exploratory analysis of a time-stamped table: deterministic, local, no model call.

Relations with the target are measured on the training period only, so that exploring does not spend
the holdout. The split matches the default one of `tabular_regression`.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.redaction import inert
from adsl.reporting.language import speaker, translate

SPLITS = (0.6, 0.8)  # end of train, end of validation, as fractions of the rows
MAX_LAG = 24
SERIES_POINTS = 300
TOP = 15
ID_PATTERN = r"\d{8}-\d{6}"


class Column(Strict):
    name: str
    missing: float
    minimum: float | None
    median: float | None
    maximum: float | None
    distinct: int
    frozen_since: str | None = None


class Point(Strict):
    at: str
    low: float | None = None
    mean: float | None = None
    high: float | None = None


class Drift(Strict):
    name: str
    train: float
    validation: float
    holdout: float
    shift: float  # holdout mean minus training mean, in training standard deviations


class Lead(Strict):
    name: str
    now: float  # correlation with the target at the same instant
    best: float
    steps_ahead: int  # how many steps before the target the best correlation appears


class Exclusion(Strict):
    name: str
    reason: str


class EdaReport(Strict):
    created: str
    target: str
    time_column: str
    rows: int
    columns_total: int
    start: str
    end: str
    step_seconds: float
    splits: list[str]  # first instant of validation and of holdout
    previous_value_correlation: float | None
    warnings: list[str] = Field(default_factory=list)
    series: list[Point]
    drift: list[Drift]
    leads: list[Lead]
    exclude: list[Exclusion]  # possible leakage
    unused: list[Exclusion]
    columns: list[Column]


_REASONS = {
    "named after the target": "se llama como el objetivo",
    "more than half empty": "más de la mitad vacía",
    "does not change after the training period": "no cambia después del periodo de entrenamiento",
    "follows the target at the same instant (possible leakage)": "sigue al objetivo en el mismo instante",
}


def _table(headers: list[str], rows: list[list[object]]) -> str:
    def cell(value: object) -> str:
        text = "–" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)
        return re.sub(r"[\r\n]+", " ", text).replace("|", "\\|")

    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(cell(c) for c in line) + " |" for line in lines)


def render(report: EdaReport, language: str = "es") -> str:
    say = speaker(language)
    why = [say("Columna", "Column"), say("Motivo", "Reason")]

    def reason(text: str) -> str:
        return say(_REASONS.get(text, text), text)

    minutes = report.step_seconds / 60
    parts = [
        f"# {say('Exploración de datos', 'Data exploration')}: {report.target}",
        say(
            f"{report.rows} filas y {report.columns_total} columnas numéricas, "
            f"del {report.start} al {report.end}, una fila cada {minutes:g} minutos.",
            f"{report.rows} rows and {report.columns_total} numeric columns, "
            f"from {report.start} to {report.end}, one row every {minutes:g} minutes.",
        ),
        say(
            f"Validación desde {report.splits[0]} y datos reservados desde {report.splits[1]}.",
            f"Validation from {report.splits[0]} and holdout from {report.splits[1]}.",
        ),
        say("## Avisos de calidad", "## Quality warnings"),
        "\n".join(f"- {translate(w, language)}" for w in report.warnings)
        or say("Sin avisos.", "No warnings."),
        say("## Cambios entre periodos", "## Changes between periods"),
        say(
            "Desplazamiento: diferencia entre la media reservada y la de entrenamiento, en desviaciones. "
            "Por encima de 1 conviene revisar.",
            "Shift: holdout mean minus training mean, in standard deviations. Look into anything above 1.",
        ),
        _table(
            say(
                "Columna|Entrenamiento|Validación|Reservado|Desplazamiento",
                "Column|Training|Validation|Holdout|Shift",
            ).split("|"),
            [[d.name, d.train, d.validation, d.holdout, d.shift] for d in report.drift],
        ),
        say("## Señales más relacionadas con el objetivo", "## Signals most related to the target"),
        say(
            "Medido solo en el periodo de entrenamiento. La correlación no demuestra causa.",
            "Measured on the training period only. Correlation does not prove cause.",
        ),
        _table(
            say(
                "Columna|En el mismo instante|Mejor|Minutos de anticipación",
                "Column|Same instant|Best|Minutes ahead",
            ).split("|"),
            [[x.name, x.now, x.best, x.steps_ahead * minutes] for x in report.leads],
        ),
        say("## Exclusiones sugeridas por posible fuga", "## Suggested exclusions (possible leakage)"),
        _table(why, [[e.name, reason(e.reason)] for e in report.exclude])
        if report.exclude
        else say("Ninguna.", "None."),
        say("## Columnas que aportan poco", "## Columns that add little"),
        _table(why, [[e.name, reason(e.reason)] for e in report.unused])
        if report.unused
        else say("Ninguna.", "None."),
        say("## Columnas", "## Columns"),
        _table(
            say(
                "Columna|Vacíos %|Mínimo|Mediana|Máximo|Distintos|Sin cambios desde",
                "Column|Missing %|Minimum|Median|Maximum|Distinct|Unchanged since",
            ).split("|"),
            [
                [
                    c.name,
                    round(100 * c.missing, 1),
                    c.minimum,
                    c.median,
                    c.maximum,
                    c.distinct,
                    c.frozen_since,
                ]
                for c in report.columns
            ],
        ),
    ]
    return inert("\n\n".join(parts) + "\n")


def write_eda(reports: Path, report: EdaReport, language: str = "es") -> Path:
    """Write eda.json and report.md in a new folder; an earlier analysis is never overwritten."""
    identifier = datetime.fromisoformat(report.created).strftime("%Y%m%d-%H%M%S")
    directory = reports / "eda" / identifier
    directory.mkdir(parents=True)
    (directory / "eda.json").write_text(report.model_dump_json(), encoding="utf-8")
    (directory / "report.md").write_text(render(report, language), encoding="utf-8")
    return directory
