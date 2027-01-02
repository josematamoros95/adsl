"""Text for people in the configured language. The engine's own messages are in English."""

from __future__ import annotations

import re
from collections.abc import Callable

Say = Callable[[str, str], str]

_VERDICTS = {
    "accepted": "Aceptada",
    "rejected": "Rechazada",
    "inconclusive": "No concluyente",
    "needs_review": "Requiere revisión",
    "failed": "Fallida",
    "cancelled": "Cancelada",
    "passed_validation": "Cumple en validación",
}

_WHERE = {"the end": "el final", "some weeks": "algunas semanas", "a random part": "una parte al azar"}
_LEVELS = {"low": "bajo", "middle": "medio", "high": "alto"}

# Longer messages come before the shorter ones they contain.
_MESSAGES = [
    (r"iteration limit reached \((\d+)\)", r"se alcanzó el límite de \1 iteración(es)"),
    (
        r"redesign needs an LLM, which this profile disables",
        "rediseñar requiere un modelo y el perfil no lo permite",
    ),
    (r"call budget does not allow another iteration", "no quedan llamadas para otra iteración"),
    (r"all (\d+) variants failed to run", r"las \1 variantes fallaron al ejecutarse"),
    (r"best on validation data; ", "la mejor en validación; "),
    (r"Confirms iteration (\d+) \((.*?)\) on the holdout", r"Confirma la iteración \1 (\2) en el holdout"),
    (r"(\d+) MB RAM free, (\d+) required", r"\1 MB de RAM libres y se necesitan \2"),
    (
        r"all acceptance criteria were met on validation and holdout data",
        "cumplió todos los criterios en validación y en holdout",
    ),
    (
        r"criteria were met on validation data but not on the holdout",
        "cumplió los criterios en validación, pero no en holdout",
    ),
    (
        r"criteria were met on validation data; the holdout was not measured",
        "cumplió los criterios en validación; no se midió el holdout",
    ),
    (
        r"tracks met the criteria on validation data, but the expert trusts none of them",
        "hubo vías que cumplieron en validación, pero la revisión experta no confía en ninguna",
    ),
    (
        r"none of the (\d+) variants met the criteria on validation data",
        r"ninguna de las \1 variantes cumplió los criterios en validación",
    ),
    (r"no track met the criteria in (\d+) round\(s\)", r"ninguna vía cumplió los criterios en \1 ronda(s)"),
    (
        r"no calls or time left for another expert review",
        "no quedan llamadas o tiempo para otra revisión experta",
    ),
    (
        r"the experiments no longer fit in an expert review",
        "los experimentos ya no caben en una revisión experta",
    ),
    (r"no track met the criteria", "ninguna vía cumplió los criterios"),
    (r"best of (\d+) variants \((.*?)\): ", r"la mejor de \1 variantes (\2): "),
    (r"not met on validation data: ", "no se cumple en validación: "),
    (r"beats_baseline_on_holdout", "superar la línea base en el holdout"),
    (r"beats_baseline", "superar la línea base"),
    (
        r"criteria were met, but the critic raised (\d+) blocking concern\(s\)",
        r"cumplió los criterios, pero la crítica dejó \1 objeción(es) bloqueante(s)",
    ),
    (
        r"criteria were met, but MLflow tracking is incomplete",
        "cumplió los criterios, pero el registro en MLflow está incompleto",
    ),
    (r"criteria were met, but there is no critic review", "cumplió los criterios, pero falta la crítica"),
    (r"MLflow tracking is incomplete", "el registro en MLflow está incompleto"),
    (r"no critic review", "sin crítica"),
    (r"this profile's data policy disables LLM calls", "el perfil no permite llamadas a modelos"),
    (r"rerun did not reproduce the result", "la repetición no reprodujo el resultado"),
    (r"metrics differ with the same seed", "las métricas cambian con la misma semilla"),
    (r"wall-clock cap reached", "se alcanzó el tiempo máximo"),
    (r"interrupted by the user during (\w+)", r"interrumpida por el usuario en \1"),
    (r"process ended unexpectedly during (\w+)", r"el proceso terminó de forma inesperada en \1"),
    (r"model call failed", "falló una llamada al modelo"),
    (r"experiment failed", "el experimento falló"),
    (r"experiment rejected", "el experimento fue bloqueado"),
    (
        r"possible leakage: (.*), named after the target; exclude unless known before it",
        r"posible fuga: \1, con nombre derivado del objetivo; excluir salvo que se conozca antes",
    ),
    (
        r"possible leakage: (.*) alone follows the target \(correlation (.*?)\)",
        r"posible fuga: \1 por sí sola sigue al objetivo (correlación \2)",
    ),
    (
        r"possible leakage: the model rests on (.*); check it is known before the target",
        r"posible fuga: el modelo se apoya en \1; comprobar que se conoce antes que el objetivo",
    ),
    (r"(\d+) rows repeat a timestamp", r"\1 filas repiten marca de tiempo"),
    (r"(\d+) gaps in time; the longest lasts (.*)", r"\1 huecos en el tiempo; el mayor dura \2"),
    (r"(\d+) columns are more than half empty", r"\1 columnas tienen más de la mitad vacía"),
    (
        r"(\d+) columns never change in the last 40% of rows",
        r"\1 columnas no cambian en el último 40 % de las filas",
    ),
    (r" and (\d+) more", r" y \1 más"),
    (r"(\S+) is empty in (\d+)% of rows", r"\1 está vacía en el \2 % de las filas"),
    (r"(\S+) keeps the value (\S+) for (\d+) rows", r"\1 mantiene el valor \2 durante \3 filas"),
    (r" from (\d{4}-\d\d-\d\d) to (\d{4}-\d\d-\d\d)", r" del \1 al \2"),
    (r"\(frozen sensor or stopped process\?\)", "(¿sensor congelado o proceso detenido?)"),
    (
        r"(\S+) has (\d+) values far outside its usual range",
        r"\1 tiene \2 valores muy fuera de su rango habitual",
    ),
    (
        r"grid search of (\d+) on (the end|some weeks|a random part) of training: best",
        lambda m: f"búsqueda en grilla de {m[1]} en {_WHERE[m[2]]} del entrenamiento: la mejor",
    ),
    (r"(\d+) more past the edges of the grid", r"\1 más allá de los bordes de la grilla"),
    (r"lowest with each value: ", "el menor con cada valor: "),
    (r"still best at the edge of the grid: ", "el mejor sigue en el borde de la grilla: "),
    (r"error analysis: ", "análisis de errores: "),
    (
        r"mean absolute error by quarter of the validation period",
        "error absoluto medio por cuarto del periodo de validación",
    ),
    (r"(low|middle|high) target (\S+)", lambda m: f"objetivo {_LEVELS[m[1]]} {m[2]}"),
    (
        r"on average it predicts (\S+) too (high|low)",
        lambda m: f"en promedio predice {m[1]} de {'más' if m[2] == 'high' else 'menos'}",
    ),
    (r"r2 would be (\S+) without that offset", r"sin ese desfase el r2 sería \1"),
    (
        r"inputs that moved most since training, in standard deviations",
        "entradas que más cambiaron desde el entrenamiento, en desviaciones estándar",
    ),
    (r", iteration (\d+): ", r", iteración \1: "),
]


def speaker(language: str) -> Say:
    """A function that picks between the Spanish and the English version of a text."""
    return lambda es, en: es if language == "es" else en


def verdict_name(verdict: str, language: str) -> str:
    return _VERDICTS.get(verdict, verdict) if language == "es" else verdict.replace("_", " ").capitalize()


def translate(text: str, language: str) -> str:
    """An engine message in this language. Anything unknown is left as it is."""
    if language != "es":
        return text
    for pattern, replacement in _MESSAGES:
        text = re.sub(pattern, replacement, text)
    return text
