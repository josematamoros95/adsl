"""A one-page report in the configured language, assembled from persisted state only.

The full record (every parameter, metric, artifact and event) stays in MLflow and the dashboard.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from adsl.contracts.investigation import InvestigationState, Iteration, Status
from adsl.redaction import inert
from adsl.reporting.language import Say, speaker, translate, verdict_name

SHOWN = 10  # experiments listed


def _cell(value: object) -> str:
    text = "–" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(_cell(c) for c in line) + " |" for line in lines)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {_cell(item)}" for item in items)


def write_report(
    directory: Path,
    state: InvestigationState,
    events: list[dict],
    calls: list[dict],
    holdout: dict | None = None,
    language: str = "es",
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "report.md"
    path.write_text(render(state, events, calls, holdout, language), encoding="utf-8")
    return path


def render(
    state: InvestigationState,
    events: list[dict],
    calls: list[dict],
    holdout: dict | None = None,
    language: str = "es",
) -> str:
    say = speaker(language)
    request = state.request
    verdict = verdict_name(state.verdict, language)
    reason = state.reason or say("sin motivo registrado", "no reason recorded")
    parts = [
        f"# {_cell(request.title)}",
        f"**{verdict}:** {_cell(translate(reason, language))}.",
        f"**{say('Objetivo', 'Objective')}:** {_cell(request.objective)}",
    ]
    if state.offline:
        parts.append(
            say(
                "> **Corrida offline:** los textos son enlatados; las mediciones son reales.",
                "> **Offline run:** the texts are canned; the measurements are real.",
            )
        )
    if state.iterations:
        parts += _results(state, language)
    parts += _competition(state, say)
    parts += _basis(state, say)
    parts += _explored(state, say)
    parts += _planned_features(state, say)
    learned = _learned(state, say)
    if learned:
        parts += [say("## Qué se aprendió", "## What was learned"), *learned]
    parts.append(say("## Revisión crítica", "## Critical review"))
    if state.critique:
        parts.append(_cell(state.critique.summary))
        names = {"blocking": say("Bloqueante", "Blocking")}
        parts.append(
            _bullets(
                [
                    f"**{names[c.severity]}:** {c.detail}" if c.severity in names else c.detail
                    for c in state.critique.concerns
                ]
            )
        )
    else:
        parts.append(_cell(translate(state.critic_note or say("No se realizó.", "Not performed."), language)))
    parts += [say("## Límites", "## Limitations"), _bullets(_limitations(state, say) + _reuse(holdout, say))]
    if state.critique and state.critique.next_steps:
        parts += [say("## Próximos pasos", "## Next steps"), _bullets(state.critique.next_steps)]
    parts += _for_the_next(state, say)
    parts += [say("## Trazabilidad", "## Provenance"), _bullets(_trace(state, calls, say))]
    if state.errors:
        parts += [say("## Errores", "## Errors"), _bullets([translate(e, language) for e in state.errors])]
    return inert("\n\n".join(p for p in parts if p) + "\n")


def _ranked(state: InvestigationState) -> list[Iteration]:
    """Best validation value first; the ones without a value last."""
    design = state.iterations[0].design
    metric = design.objective_metric
    higher = any(c.metric == metric and c.op == ">=" for c in design.acceptance_criteria)
    tried = [i for i in state.iterations if i.result and not i.final]
    scored = [i for i in tried if metric in i.result.metrics]
    scored.sort(key=lambda i: i.result.metrics[metric], reverse=higher)
    return scored + [i for i in tried if i not in scored]


def _results(state: InvestigationState, language: str) -> list[str]:
    say = speaker(language)
    design = state.iterations[0].design
    metric = design.objective_metric
    criteria = ", ".join(f"`{c.metric} {c.op} {c.threshold:g}`" for c in design.acceptance_criteria)
    ranked = _ranked(state)
    final = next((i for i in state.iterations if i.final and i.result), None)
    best = final or (ranked[0] if ranked else None)
    if best and f"holdout_baseline_{metric}" in best.result.metrics:
        both = (
            "superar la línea base en validación y en holdout",
            "beat the baseline on validation and holdout",
        )
        criteria += f"; {say(*both)}"
    parts = [
        f"**{say('Criterios, fijados de antemano', 'Criteria, fixed beforehand')}:** {criteria}",
        say("## Resultado", "## Result"),
    ]
    if best is None:
        return [*parts, say("No se ejecutó ningún experimento.", "No experiment was run.")]
    metrics = best.result.metrics
    if metrics:
        main = [m for m in metrics if f"baseline_{m}" in metrics] or [metric]
        main.sort(key=lambda m: m != metric)
        kinds = ("baseline", "train", "holdout", "holdout_baseline")
        parts.append(
            f"{say('Mejor experimento', 'Best experiment')}: **{_cell(_name(best, say))}**. "
            f"{_cell(translate(best.design.hypothesis, language))}"
        )
        parts.append(
            _table(
                say(
                    "Métrica|Validación|Línea base|Entrenamiento|Holdout|Línea base en holdout",
                    "Metric|Validation|Baseline|Training|Holdout|Holdout baseline",
                ).split("|"),
                [[m, metrics[m], *(metrics.get(f"{p}_{m}") for p in kinds)] for m in main],
            )
        )
        parts.append(
            f"{say('Configuración', 'Configuration')}: "
            f"`{_cell(json.dumps(best.result.parameters, ensure_ascii=False))}`"
        )
        parts.append(_bullets([translate(note, language) for note in _notes(best.result.summary)]))
    else:
        parts.append(f"{say('Sin métricas', 'No metrics')}: {_cell(best.result.error)}")
    if len(ranked) > 1:
        rows = [
            [
                _name(i, say),
                i.result.metrics.get(metric, i.result.error_kind),
                verdict_name(i.evaluation.decision, language) if i.evaluation else None,
            ]
            for i in ranked[:SHOWN]
        ]
        parts.append(
            _table(
                [
                    say("Experimento", "Experiment"),
                    f"{metric} {say('en validación', 'on validation')}",
                    say("Decisión", "Decision"),
                ],
                rows,
            )
        )
        if len(ranked) > SHOWN:
            parts.append(
                say(
                    f"Se muestran los {SHOWN} mejores de {len(ranked)}.",
                    f"The best {SHOWN} of {len(ranked)} are shown.",
                )
            )
    return parts


def _name(iteration: Iteration, say: Say) -> str:
    label = iteration.track or iteration.variant
    return f"{label} ({iteration.number})" if label else f"{say('Iteración', 'Iteration')} {iteration.number}"


def _notes(summary: str) -> list[str]:
    """The warnings and error analysis of a job's summary, one by one."""
    return [
        part.removeprefix("warning: ") for part in re.split(r"; (?=warning: |error analysis: )", summary)[1:]
    ]


def _basis(state: InvestigationState, say: Say) -> list[str]:
    library = state.library
    if not library:
        return []
    title = say("## Base teórica", "## Theoretical basis")
    review = library.review
    if not review:
        why = library.problems[-1] if library.problems else say("no hubo resultados útiles", "nothing useful")
        return [title, f"{say('No hay', 'None')}: {_cell(why)}."]
    used = {
        i.track or say("Iteración", "Iteration") + f" {i.number}": i.design.papers for i in state.iterations
    }
    findings = [*review.findings, *review.pitfalls]
    cited = {p for f in findings for p in f.papers} | {p for ids in used.values() for p in ids}
    numbers = {p.id: n for n, p in enumerate((p for p in library.papers if p.id in cited), 1)}

    def marks(ids: list[str]) -> str:
        return ", ".join(str(numbers[i]) for i in sorted(set(ids), key=numbers.get))

    careful = say("Cuidado", "Beware")
    lines = [f"{f.text} (ref. {marks(f.papers)})" for f in review.findings]
    lines += [f"**{careful}:** {f.text} (ref. {marks(f.papers)})" for f in review.pitfalls]
    lines += [
        f"**{name}** {say('se apoya en', 'relies on')} ref. {marks(ids)}" for name, ids in used.items() if ids
    ]
    unread = say("solo resumen", "abstract only")
    undated = say("s. f.", "n.d.")
    references = [
        f"{numbers[p.id]}. {_cell(p.authors)} ({p.year or undated}). {_cell(p.title)}. {p.reference}"
        + ("" if p.full_text else f" ({unread})")
        for p in library.papers
        if p.id in numbers
    ]
    return [title, _cell(review.summary), _bullets(lines), "\n".join(references)]


def _for_the_next(state: InvestigationState, say: Say) -> list[str]:
    found, request = state.retrospective, state.request
    if not found:
        return []
    groups = [
        (say("Aprendido", "Learned"), found.learned),
        (say("Descartado", "Refuted"), found.refuted),
        (say("Por resolver", "Open"), found.open_questions),
        (say("Por probar", "To try"), found.next_directions),
    ]
    title = say("## ¿Volver a empezar?", "## Start again?")
    lines = [f"**{name}:** {text}" for name, texts in groups for text in texts]
    lines += [f"**{say('Objeción del crítico', 'Objection of the critic')}:** {x}" for x in state.objections]
    if state.focus:
        lines.append(f"**{say('Foco del nuevo ciclo', 'Focus of the new cycle')}:** {state.focus.focus}")
    decision = say("Sí", "Yes") if found.restart else say("No", "No")
    number = f"{say('Ciclo', 'Cycle')} {request.cycle} {say('de', 'of')} {request.cycles}"
    return [title, f"{decision}. {_cell(found.reason)} ({number})", _bullets(lines)]


def _explored(state: InvestigationState, say: Say) -> list[str]:
    """What the team agreed on about the data before planning."""
    found = state.exploration
    if not found:
        return []
    title = say("## Lo que el equipo halló en los datos", "## What the team found in the data")
    brief = found.brief
    measured = _measured(found.facts or {}, say)
    if not brief:
        if found.analysts and state.features and state.features.plan:
            return [title, *measured]  # the feature plan closes the study
        why = found.problems[-1] if found.problems else say("solo se midió la tabla", "only measured")
        nobody = f"{say('Sin acuerdo del equipo', 'No agreement of the team')}: {_cell(why)}."
        return [title, *measured, nobody]
    groups = [
        (say("Limpieza", "Cleaning"), brief.cleaning),
        (say("Relación", "Relation"), brief.relations),
        (say("Variables", "Features"), brief.features),
        (say("Riesgo", "Risk"), brief.risks),
    ]
    lines = [f"**{name}:** {text}" for name, texts in groups for text in texts]
    team = say(
        f"{sum(len(a.findings) for a in found.analysts)} hallazgos de {len(found.analysts)} investigadores, "
        f"{len(found.answers)} mediciones pedidas y {len(found.doubts)} dudas del crítico.",
        f"{sum(len(a.findings) for a in found.analysts)} findings of {len(found.analysts)} researchers, "
        f"{len(found.answers)} measurements asked for and {len(found.doubts)} doubts of the critic.",
    )
    return [title, *measured, _cell(brief.summary), _bullets(lines), team]


def _competition(state: InvestigationState, say: Say) -> list[str]:
    """Where the submission is and how it was made."""
    work = state.competition
    if not work:
        return []
    title = say("## Concurso", "## Competition")
    lines = []
    if work.submission:
        lines.append(
            say(
                f"**Archivo para subir:** `{work.submission}`, hecho con la iteración {work.iteration}, "
                "entrenada de nuevo con todas las filas. ADSL no lo sube.",
                f"**File to upload:** `{work.submission}`, made with iteration {work.iteration}, trained "
                "again on every row. ADSL does not upload it.",
            )
        )
    else:
        why = work.problems[-1] if work.problems else say("no hubo experimento que usar", "no experiment")
        lines.append(f"**{say('Sin archivo de envío', 'No submission')}:** {why}")
    for join in work.plan.joins if work.plan else []:
        lines.append(f"**{say('Unión', 'Join')} {join.table}** ({', '.join(join.on)}): {join.reason}")
    done = work.prepared
    if done and done["parts"] > 1:
        lines.append(
            say(
                f"La búsqueda, la validación y el holdout usaron 1 de {done['parts']} partes de los datos; "
                "cada parte tiene después su propio modelo.",
                f"The search, validation and the holdout used 1 of {done['parts']} parts of the data; each "
                "part then has a model of its own.",
            )
        )
    if done and done["split"] == "weeks":
        lines.append(
            say(
                "Validación y holdout son semanas completas repartidas en el entrenamiento. El modelo "
                "también aprende de semanas posteriores, así que el error local puede ser optimista.",
                "Validation and the holdout are whole weeks spread over training. The model also learns from "
                "later weeks, so the local error may be optimistic.",
            )
        )
    if done and (lost := done["left_out_because_test_lacks_them"]):
        lines.append(f"**{say('Columnas que test no tiene', 'Columns that test lacks')}:** {', '.join(lost)}")
    return [title, _bullets(lines)]


def _planned_features(state: InvestigationState, say: Say) -> list[str]:
    """What the person approved with the design."""
    work = state.features
    if not work:
        return []
    title, plan = say("## Plan de variables", "## Feature plan"), work.plan
    if not plan:
        return [title, _cell(work.problems[-1]) if work.problems else ""]
    lines = [f"**{say('Excluida', 'Excluded')} {e.column}:** {e.reason}" for e in plan.exclude]
    lines += [f"**Base, {s.label}:** {s.reason}" for s in plan.base]
    for one in plan.variations:
        less = [f"{say('sin', 'without')} {plan.base[n - 1].label}" for n in one.without]
        changes = "; ".join([*less, *(f"+ {s.label} ({s.reason})" for s in one.add)])
        lines.append(f"**{one.name}:** {one.hypothesis} {changes}")
    return [title, _cell(plan.summary), _bullets(lines)] if lines else [title, _cell(plan.summary)]


def _measured(facts: dict, say: Say) -> list[str]:
    """The findings of the EDA. Investigations made before it have none of these."""
    groups = {
        "possible_leakage": say("Posible fuga", "Possible leakage"),
        "frozen_inputs": say("Señales congeladas", "Frozen signals"),
        "outliers_in_inputs": say("Con valores extremos", "With outliers"),
        "signals_ahead_of_the_target": say("Señales adelantadas", "Signals ahead of the target"),
    }
    if not groups.keys() & facts.keys():
        return []
    lines = [
        f"**{name}:** {', '.join(item['column'] for item in facts[key][:8])}"
        for key, name in groups.items()
        if facts.get(key)
    ]
    rows = say(
        f"Análisis exploratorio de {facts['rows']} filas de entrenamiento, sin llamar al modelo.",
        f"Exploratory analysis of {facts['rows']} training rows, with no model call.",
    )
    return [rows, _bullets(lines)] if lines else [rows]


def _learned(state: InvestigationState, say: Say) -> list[str]:
    parts = []
    if state.reviews:
        last = state.reviews[-1].review
        parts.append(f"**{say('Decisión experta', 'Expert')}:** {_cell(last.summary)}")
    lessons = [x for r in state.reviews for x in r.review.lessons]
    parts.append(_bullets(list(dict.fromkeys(lessons))))
    dropped = [
        f"**{say('Descartada', 'Dropped')} {s.track}:** {s.reason}"
        for r in state.reviews
        for s in r.review.stopped
    ]
    guidance = [
        f"**{say('Indicación de la persona', 'Guidance from the person')}:** {r.note}"
        for r in state.reviews
        if r.note
    ]
    helped = [
        f"**{c.track} {say('consultó a', 'asked')} {c.helper}:** {c.answer}"
        for c in state.consultations
        if c.answer
    ]
    if state.talk:
        last = [n for n in state.talk if n.round == state.talk[-1].round]
        text = say(
            f"Los investigadores conversaron {len(state.talk)} veces; en la última ronda propusieron",
            f"The researchers spoke {len(state.talk)} times; in the last round they proposed",
        )
        helped.append(f"**{text}:** " + "; ".join(f"{n.track}: {n.proposal}" for n in last))
    parts.append(_bullets(dropped + helped + guidance))
    return [p for p in parts if p]


def _reuse(holdout: dict | None, say: Say) -> list[str]:
    if not holdout or holdout["experiments"] < 2:
        return []
    return [
        say(
            f"Este holdout ya fue medido por {holdout['experiments']} experimentos en "
            f"{holdout['investigations']} investigaciones: elegir el mejor lo vuelve optimista.",
            f"This holdout has been measured by {holdout['experiments']} experiments in "
            f"{holdout['investigations']} investigations: choosing the best makes it optimistic.",
        )
    ]


def _limitations(state: InvestigationState, say: Say) -> list[str]:
    items = [
        say(
            "Vale solo para estos datos, este corte y esta semilla.",
            "It holds only for this data, split and seed.",
        )
    ]
    compared = sum(1 for i in state.iterations if not i.final)
    if compared > 1:
        items.append(
            say(
                f"Se compararon {compared} configuraciones con la misma validación, que queda optimista: "
                "conviene mirar el holdout.",
                f"{compared} configurations were compared on the same validation data, which makes it "
                "optimistic: prefer the holdout.",
            )
        )
    if any(i.design.job_type == "synthetic_regression" for i in state.iterations):
        items.append(
            say(
                "Los datos son sintéticos: no dicen nada de procesos reales.",
                "The data is synthetic: it says nothing about real processes.",
            )
        )
    if state.verdict is Status.NEEDS_REVIEW:
        items.append(
            say(
                "Una persona debe revisarla antes de usar el resultado.",
                "A person must review it before the result is used.",
            )
        )
    return items + (state.triage.risks if state.triage else [])


def _trace(state: InvestigationState, calls: list[dict], say: Say) -> list[str]:
    request = state.request
    missing = say("no disponible", "not available")
    items = [
        f"{say('Investigación', 'Investigation')} `{request.investigation_id}`, "
        f"{say('perfil', 'profile')} {request.profile}, "
        f"{request.created_at:%Y-%m-%d %H:%M} UTC",
        f"MLflow: `{state.mlflow_run_id or missing}` "
        + say("(detalle de cada experimento)", "(details of every experiment)"),
    ]
    if request.project:
        learned = len(state.earlier.investigations) if state.earlier else 0
        items.append(
            say(
                f"Proyecto {request.project}: aprendió de {learned} investigación(es) anterior(es)",
                f"Project {request.project}: learned from {learned} earlier investigation(s)",
            )
        )
    if request.follows:
        items.append(f"{say('Continúa la investigación', 'Continues investigation')} `{request.follows}`")
    if result := next((i.result for i in reversed(state.iterations) if i.result), None):
        items.append(
            f"{say('Datos', 'Data')} `{result.dataset_hash or missing}`, "
            f"{say('código', 'code')} `{result.code_revision}`, {say('semilla', 'seed')} {result.random_seed}"
        )
    used = f"{say('Llamadas al modelo', 'Model calls')}: {len(calls)}"
    sent, received = (sum(call[f"{way}_tokens"] or 0 for call in calls) for way in ("input", "output"))
    if sent or received:
        used += say(
            f" ({sent} tokens de entrada, {received} de salida)", f" ({sent} tokens in, {received} out)"
        )
    return [*items, used]
