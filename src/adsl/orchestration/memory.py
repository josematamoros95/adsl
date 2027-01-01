"""What a project remembers: the expert's lessons and the best experiment of each finished investigation.

Only investigations with the same project, profile and offline mode share it. Like a follow-up, it leaves out
the holdout and everyone who saw it: a verdict or the critic's advice would leak held-out results.
"""

from __future__ import annotations

from adsl.contracts.investigation import EarlierWork, InvestigationState
from adsl.execution.registry import JobRegistry, RegistryError
from adsl.orchestration.tracks import MAX_EARLIER_EXPERIMENTS, MAX_LESSONS, best_iteration

MAX_INVESTIGATIONS = 20


def recall(states: list[InvestigationState], registry: JobRegistry) -> EarlierWork | None:
    """`states`: finished investigations of one project, oldest first."""
    lessons, experiments, sources = [], [], []
    for state in states:
        found = [text for record in state.reviews for text in record.review.lessons]
        best = _best(state, registry)
        if found or best:
            lessons += found
            experiments += [best] if best else []
            sources.append(str(state.request.investigation_id))
    if not sources:
        return None
    return EarlierWork(
        objective=f"Earlier investigations of the project {states[-1].request.project}",
        lessons=list(dict.fromkeys(lessons))[-MAX_LESSONS:],
        experiments=experiments[-MAX_EARLIER_EXPERIMENTS:],
        investigations=sources,
    )


def join(project: EarlierWork | None, followed: EarlierWork | None) -> EarlierWork | None:
    """The followed investigation comes last: it is the closest to the new question."""
    if not project or not followed:
        return project or followed
    update = {
        "lessons": list(dict.fromkeys([*project.lessons, *followed.lessons]))[-MAX_LESSONS:],
        "experiments": [*project.experiments, *followed.experiments][-MAX_EARLIER_EXPERIMENTS:],
        "investigations": project.investigations,
    }
    return followed.model_copy(update=update)


def _best(state: InvestigationState, registry: JobRegistry) -> dict | None:
    done = [i for i in state.iterations if not i.final and i.result and i.result.status == "succeeded"]
    if not done:
        return None
    first = state.iterations[0].design
    try:
        job_type = registry.get(first.job_type)
    except RegistryError:
        return None
    measured = [i for i in done if first.objective_metric in i.result.metrics]
    if not measured:
        return None
    best = best_iteration(measured, job_type, first)
    hidden = job_type.holdout_metrics
    return {
        "objective": state.request.objective[:300],
        "job_type": first.job_type,
        "track": best.label,
        "parameters": best.result.parameters,
        "metrics": {k: v for k, v in best.result.metrics.items() if k not in hidden},
    }
