"""Command line interface."""

from __future__ import annotations

import re
import sys
import time
import webbrowser
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import psutil
import typer
import yaml

from adsl.config import ConfigError, Lab, init_home, load_lab, new_profile
from adsl.contracts.investigation import InvestigationRequest, InvestigationState, Stage, Status
from adsl.contracts.llm import ExperimentDesign
from adsl.execution.awake import awake
from adsl.redaction import printable
from adsl.variants import VariantSpec, expand

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False, help="Autonomous Data Science Lab")
Offline = Annotated[bool, typer.Option("--offline", help="Use canned model replies; make no model call.")]


@app.callback()
def _console() -> None:
    """Autonomous Data Science Lab"""
    for stream in (sys.stdout, sys.stderr):  # model text may not fit the console's code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def _echo(message: object = "", err: bool = False) -> None:
    """Titles, column names and model text must not control the terminal."""
    typer.echo(printable(message), err=err)


def _fail(message: object) -> typer.Exit:
    _echo(f"error: {message}", err=True)
    return typer.Exit(1)


def _lab() -> Lab:
    try:
        return load_lab()
    except ConfigError as exc:
        raise _fail(exc) from None


class Refused(Exception):
    """The lab did not take the request, for a reason worth showing without a traceback."""


def _attempt(
    lab: Lab, profile: str, offline: bool, action, pace: float = 0, patient: bool = False
) -> InvestigationState:
    """Raises Refused, or LabBusyError if another run is active."""
    from adsl.execution.registry import RegistryError
    from adsl.llm.fake import FakeBackend
    from adsl.orchestration.engine import Engine, RequestError

    try:
        backend = FakeBackend(seconds_per_reply=pace) if offline else None
        return action(Engine(lab, profile, backend, patient=patient))
    except (ConfigError, RegistryError, RequestError, NotImplementedError, KeyError) as exc:
        raise Refused(str(exc)) from None


def _drive(lab: Lab, profile: str, offline: bool, action) -> None:
    from adsl.orchestration.lock import LabBusyError

    try:
        state = _attempt(lab, profile, offline, action)
    except (Refused, LabBusyError) as exc:
        raise _fail(exc) from None
    _show(state)
    _start_again(lab, state)
    if state.status is Status.FAILED:
        raise typer.Exit(1)


def _start_again(lab: Lab, state: InvestigationState) -> None:
    """Queue the next cycle of an investigation that ended without an answer."""
    from adsl.execution.registry import JobRegistry
    from adsl.orchestration.cycles import goes_on, next_cycle
    from adsl.orchestration.queue import Queue

    if state.status is Status.AWAITING_APPROVAL or not goes_on(state) or not state.iterations:
        return
    registry = JobRegistry.for_profile(lab.profile(state.request.profile))
    job_type = registry.get(state.iterations[0].design.job_type)
    item = next_cycle(state, job_type, lab.settings.language)
    number = Queue(lab.db_path).add(item)
    _echo(f"cycle {item.request.cycle} of {item.request.cycles} queued as {number}, with what was learned")


def _show(state: InvestigationState) -> None:
    _echo(f"investigation: {state.request.investigation_id}")
    _echo(f"status:        {state.status} (stage {state.stage})")
    if state.reason:
        _echo(f"reason:        {state.reason}")
    for i in state.iterations:
        metrics = i.result.metrics if i.result else {}
        shown = ", ".join(
            f"{k}={metrics[k]:.4g}" for k in metrics if not k.startswith(("baseline_", "holdout_"))
        )
        decision = i.evaluation.decision if i.evaluation else "not evaluated"
        name = f"  [{'final: ' if i.final else ''}{i.label}]" if i.label else ""
        _echo(f"iteration {i.number}:   {decision}  {shown}{name}")
    for error in state.errors:
        _echo(f"error:         {error}")
    if state.mlflow_run_id:
        _echo(f"mlflow run:    {state.mlflow_run_id}")
    if work := state.competition:
        _echo(
            f"submission:    {work.submission or 'none; ' + (work.problems or ['it did not get there'])[-1]}"
        )
        if work.submission:
            _echo(f"made with:     iteration {work.iteration}; upload the file yourself")
    if state.report_path:
        _echo(f"report:        {state.report_path}")
    for record in state.reviews:
        _echo(f"expert, round {record.round}: {record.review.decision}. {record.review.summary}")
    if state.status is Status.AWAITING_APPROVAL:
        offline = " --offline" if state.offline else ""
        _echo(f"to continue:   adsl approve {state.request.investigation_id}{offline}")
        if state.stage is Stage.LIBRARY:
            _echo("these searches would leave this machine, to arXiv and OpenAlex:")
            for query in state.library.queries:
                _echo(f"  - {query}")
            _echo("to skip them:  add --no-papers to that command")
        if state.request.tracks or state.stage is Stage.LIBRARY:
            _echo('to redirect:   add --note "what you want instead" to that command')


@app.command()
def init(
    language: Annotated[str, typer.Option(help="es | en: reports, model texts and the lab's page.")] = "es",
) -> None:
    """Create missing configuration files and directories; never overwrite."""
    try:
        created = init_home(language=language)
    except ConfigError as exc:
        raise _fail(exc) from None
    for path in created:
        _echo(f"created {path}")
    _echo("ready" if created else "nothing to create")


@app.command(name="new-profile")
def add_profile(
    name: Annotated[str, typer.Argument(help="Lower case letters, digits, - and _.")],
    data: Annotated[Path, typer.Option(help="Folder with your data files; created if missing.")],
    kind: Annotated[
        str, typer.Option(help="tables (parquet) or images (.npz, or .zip with a folder per class).")
    ] = "tables",
    llm: Annotated[
        bool,
        typer.Option("--llm", help="Let the model see column names, parameters and metrics; never rows."),
    ] = False,
) -> None:
    """Create a profile for the data in one of your folders."""
    try:
        _echo(f"created {new_profile(_lab(), name, data.resolve(), llm, kind)}")
    except (ConfigError, OSError) as exc:
        raise _fail(exc) from None


@app.command()
def fetch(
    connection: Annotated[str | None, typer.Argument(help="Omit it to list your connections.")] = None,
    values: Annotated[list[str] | None, typer.Argument(help="key=value for each parameter.")] = None,
) -> None:
    """Download data with one of your connections (config/connections.yaml)."""
    from adsl.connections import fetch as download
    from adsl.connections import load_connections

    lab = _lab()
    try:
        if connection is None:
            known = load_connections(lab)
            for name, c in known.items():
                needs = " ".join(f"{p}=..." for p in c.params)
                _echo(f"{name} {needs}".strip() + f"  [{c.profile}] {c.description}")
            if not known:
                _echo("no connections yet; describe yours in config/connections.yaml")
            return
        pairs = [v.partition("=") for v in values or []]
        if bad := [key for key, equals, _ in pairs if not equals]:
            raise ConfigError(f"write key=value instead of {bad[0]!r}")
        found = download(lab, connection, {key: value for key, _, value in pairs})
    except (ConfigError, OSError) as exc:
        raise _fail(exc) from None
    for path in found:
        _echo(f'--dataset "{path}"')
    if not found:
        _echo("the command ended well, but no parquet file is new")


@app.command()
def run(
    objective: str,
    profile: Annotated[str | None, typer.Option(help="Project profile; default from settings.yaml.")] = None,
    mode: Annotated[str, typer.Option(help="exploration | optimization | debugging")] = "exploration",
    title: Annotated[str | None, typer.Option()] = None,
    dataset: Annotated[list[str] | None, typer.Option(help="Absolute path inside the data roots.")] = None,
    design: Annotated[
        Path | None, typer.Option(help="YAML design for the first iteration; may list variants.")
    ] = None,
    target: Annotated[
        str | None, typer.Option(help="Without --design: the column to predict, needed with a table.")
    ] = None,
    time_column: Annotated[
        str | None, typer.Option(help="With --target: the column with the time. Without it, a random split.")
    ] = None,
    max_iterations: Annotated[int, typer.Option()] = 3,
    max_calls: Annotated[int | None, typer.Option(help="Model call budget; fits the iterations.")] = None,
    max_minutes: Annotated[float, typer.Option()] = 60,
    require_approval: Annotated[bool, typer.Option("--require-approval")] = False,
    tracks: Annotated[
        int, typer.Option(min=0, max=6, help="Lines of work in parallel, judged together by an expert.")
    ] = 0,
    rounds: Annotated[int, typer.Option(min=1, max=8, help="With --tracks: rounds at most.")] = 3,
    review: Annotated[
        bool, typer.Option("--review", help="With --tracks: pause after every expert decision for yours.")
    ] = False,
    papers: Annotated[
        bool, typer.Option("--papers", help="Search published papers first; you approve the searches.")
    ] = False,
    explore: Annotated[
        bool, typer.Option(help="With a table: the team studies the EDA before planning (5 model calls).")
    ] = True,
    features: Annotated[
        bool,
        typer.Option(
            help="With a table: a plan of features from the EDA, approved with the design (1 call)."
        ),
    ] = True,
    cycles: Annotated[
        int,
        typer.Option(min=1, max=6, help="If rejected or inconclusive, start again with what was learned."),
    ] = 1,
    autonomous: Annotated[
        bool,
        typer.Option("--autonomous", help="With --cycles: approving one plan covers the next cycles."),
    ] = False,
    project: Annotated[
        str | None,
        typer.Option(help="Learn from this project's earlier investigations, and teach the next ones."),
    ] = None,
    talk: Annotated[
        bool, typer.Option("--talk", help="With --tracks: a researcher per track, who talk every round.")
    ] = False,
    consult: Annotated[
        bool,
        typer.Option(help="With --tracks: one that fails or falls behind may ask the best, once a round."),
    ] = True,
    follow: Annotated[
        str | None,
        typer.Option(help="Continue this investigation: its data, criteria, best design, lessons."),
    ] = None,
    queue: Annotated[
        bool, typer.Option("--queue", help="Leave it for 'adsl work' instead of running.")
    ] = False,
    offline: Offline = False,
) -> None:
    """Run one investigation."""
    lab = _lab()
    manual, variants, earlier = None, [], None
    if follow:
        prior = _load(lab, follow)
        if prior.status is Status.RUNNING:
            raise _fail("that investigation is still running")
        if prior.request.competition:
            raise _fail("a competition is not followed: run 'adsl kaggle' again, with --project to learn")
        profile = profile or prior.request.profile
        dataset = dataset or prior.request.datasets
        project = project or prior.request.project
        manual, earlier = _follow_up(lab, prior, profile, offline)
        if not manual and not design and not target:
            target, time_column = prior.request.target, prior.request.time_column
    if offline and tracks and (design or manual):
        raise _fail("offline replies cannot plan tracks for a design; drop --offline or the design")
    try:
        if design:
            content = yaml.safe_load(design.read_text(encoding="utf-8"))
            sweep = content.pop("variants", None) if isinstance(content, dict) else None
            manual = ExperimentDesign.model_validate(content)
            if sweep is not None:
                variants = expand(VariantSpec.model_validate(sweep), manual.parameters)
                max_iterations = len(variants)  # one approval and one critic call cover all of them
        request = InvestigationRequest(
            title=title or objective[:80],
            objective=objective,
            mode=mode,
            profile=profile or lab.settings.default_profile,
            datasets=dataset or [],
            target=target,
            time_column=time_column,
            max_iterations=max_iterations,
            max_llm_calls=max_calls
            if max_calls is not None
            else 12
            if variants
            else max(12, 3 * rounds + 6 if tracks else max_iterations + 5)
            + 2 * papers
            + (7 if explore else 2 * features) * bool(dataset)
            + 4 * (cycles > 1)
            + talk * (tracks * rounds + max(0, tracks - 3)),
            max_runtime_minutes=max_minutes,
            approval_required=require_approval,
            tracks=tracks,
            max_rounds=rounds,
            pause_after_review=review,
            papers=papers,
            explore=explore,
            features=features,
            cycles=cycles,
            autonomous=autonomous,
            project=project,
            consult=consult,
            talk=talk,
            follows=prior.request.investigation_id if follow else None,
        )
        if (target or time_column) and manual:
            raise ValueError("the design already says the target and the time column")
        if time_column and not target:
            raise ValueError("--time-column needs --target")
        if autonomous and cycles < 2:
            raise ValueError("--autonomous needs --cycles")
        if talk and not tracks:
            raise ValueError("--talk needs --tracks")
        if review and not tracks:
            raise ValueError("--review needs --tracks")
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise _fail(exc) from None
    if variants:
        _echo(f"{len(variants)} variants, then the best one once more with the holdout")
    if queue:
        from adsl.orchestration.queue import Queue, RunItem

        item = RunItem(request=request, manual=manual, variants=variants, earlier=earlier, offline=offline)
        _echo(f"queued as {Queue(lab.db_path).add(item)}; 'adsl work' runs the queue")
        return
    _drive(lab, request.profile, offline, lambda engine: engine.start(request, manual, variants, earlier))


def _follow_up(lab: Lab, prior: InvestigationState, profile: str, offline: bool):
    from adsl.execution.registry import JobRegistry, RegistryError
    from adsl.orchestration.cycles import carry_on

    job_type = None
    if prior.iterations:
        try:
            job_type = JobRegistry.for_profile(lab.profile(profile)).get(prior.iterations[0].design.job_type)
        except (ConfigError, RegistryError) as exc:
            raise _fail(exc) from None
    return carry_on(prior, job_type, offline=offline)


@app.command()
def kaggle(
    folder: Annotated[Path, typer.Argument(help="With train.csv, test.csv and the sample submission.")],
    target: Annotated[str, typer.Option(help="The column of train to predict.")],
    metric: Annotated[str, typer.Option(help="Of the competition: rmsle, rmse or mae.")],
    about: Annotated[str, typer.Option(help="What the data is, in a sentence: the team reads it.")] = "",
    time_column: Annotated[
        str | None, typer.Option(help="Found alone if train and test share one column with dates.")
    ] = None,
    goal: Annotated[
        float | None, typer.Option(help="Error to reach on validation and holdout; default: the mean's.")
    ] = None,
    tracks: Annotated[int, typer.Option(min=2, max=6)] = 3,
    rounds: Annotated[int, typer.Option(min=1, max=8)] = 3,
    explore: Annotated[
        bool,
        typer.Option("--team", help="A researcher per track studies the EDA, and they talk every round."),
    ] = False,
    papers: Annotated[
        bool, typer.Option("--papers", help="Search published papers first (2 more calls); it waits for you.")
    ] = False,
    max_calls: Annotated[
        int | None, typer.Option(help="Model calls at most; fits the team. models.yaml has its own cap.")
    ] = None,
    max_minutes: Annotated[float, typer.Option()] = 240,
    project: Annotated[str | None, typer.Option(help="Learn within this project.")] = None,
    queue: Annotated[bool, typer.Option("--queue", help="Leave it for 'adsl work'.")] = False,
) -> None:
    """Solve a competition alone, from its CSV files to a submission file. You upload it.

    It does not stop for approvals: starting it approves the plan. Only the searches of --papers wait for
    yours, because they leave this machine. Models see names of tables and columns,
    counts and metrics, never rows.
    """
    from adsl.jobs.competition import files_problem

    lab = _lab()
    folder = folder.resolve()
    files = sorted(folder.glob("*.csv"))
    if problem := files_problem([f.name for f in files]):
        raise _fail(f"{folder}: {problem}")
    try:
        profile = _competition_profile(lab, folder)
        request = InvestigationRequest(
            title=f"Kaggle: {folder.name}"[:200],
            objective=f"Predict {target} in the test rows with the lowest {metric}. {about}".strip(),
            mode="optimization",
            profile=profile,
            datasets=[str(f) for f in files],
            target=target,
            time_column=time_column,
            competition={"metric": metric, "goal": goal},
            tracks=tracks,
            max_rounds=rounds,
            explore=explore,
            talk=explore,
            papers=papers,
            max_llm_calls=max_calls
            if max_calls is not None
            else 15 + 4 * papers + explore * (max(3, tracks) + 1 + tracks * rounds),
            max_runtime_minutes=max_minutes,
            project=project,
        )
    except (ConfigError, OSError, ValueError) as exc:
        raise _fail(exc) from None
    if queue:
        from adsl.orchestration.queue import Queue, RunItem

        _echo(f"queued as {Queue(lab.db_path).add(RunItem(request=request))}; 'adsl work' runs the queue")
        return
    _drive(lab, profile, False, lambda engine: engine.start(request))


def _competition_profile(lab: Lab, folder: Path) -> str:
    """One profile per competition folder, which lets models see names and metrics."""
    name = "kaggle-" + (re.sub(r"[^a-z0-9]+", "-", folder.name.lower()).strip("-") or "data")
    if (lab.home / "config" / "profiles" / f"{name}.yaml").exists():
        known = [Path(root).resolve() for root in lab.profile(name).data_roots]
        if folder not in known:
            raise ConfigError(f"profile {name} is for another folder: {', '.join(map(str, known))}")
    else:
        new_profile(lab, name, folder, llm=True)
        _echo(f"created profile {name}: models may see names of columns and metrics, never rows")
    return name


@app.command()
def run_demo(
    offline: Offline = False,
    tracks: Annotated[bool, typer.Option("--tracks", help="Three parallel tracks and an expert.")] = False,
    review: Annotated[bool, typer.Option("--review", help="Pause after every expert decision.")] = False,
    papers: Annotated[bool, typer.Option("--papers", help="With the librarian.")] = False,
    project: Annotated[str | None, typer.Option(help="Learn within this project.")] = None,
    title: Annotated[str, typer.Option()] = "Synthetic regression demo",
    queue: Annotated[
        bool, typer.Option("--queue", help="Leave it for 'adsl work' instead of running.")
    ] = False,
) -> None:
    """Run the synthetic demo with the demo profile."""
    request = InvestigationRequest(
        title=title,
        objective="Find a tree ensemble that explains at least 80% of the variance of a synthetic target.",
        mode="optimization",
        profile="demo",
        tracks=3 if tracks else 0,
        pause_after_review=tracks and review,
        max_llm_calls=12 + 2 * papers + 3 * tracks,
        papers=papers,
        project=project,
    )
    lab = _lab()
    if queue:
        from adsl.orchestration.queue import Queue, RunItem

        number = Queue(lab.db_path).add(RunItem(request=request, offline=offline))
        _echo(f"queued as {number}; 'adsl work' runs the queue")
        return
    _drive(lab, "demo", offline, lambda engine: engine.start(request))


@app.command()
def approve(
    investigation_id: str,
    note: Annotated[
        str | None,
        typer.Option(help="With tracks or searches: guidance. What was proposed is made again."),
    ] = None,
    no_papers: Annotated[
        bool, typer.Option("--no-papers", help="Continue without the searches that wait for approval.")
    ] = False,
    offline: Offline = False,
) -> None:
    """Approve an investigation that is waiting, and continue it."""
    from adsl.orchestration.lock import LabBusyError
    from adsl.orchestration.queue import ApproveItem, Queue

    lab = _lab()
    state = _load(lab, investigation_id)
    request = state.request
    if state.status is not Status.AWAITING_APPROVAL:
        raise _fail(f"investigation is {state.status}, not awaiting approval")
    try:
        done = _attempt(
            lab, request.profile, offline, lambda e: e.approve(investigation_id, note, papers=not no_papers)
        )
    except Refused as exc:
        raise _fail(exc) from None
    except LabBusyError:
        item = ApproveItem(
            investigation_id=investigation_id,
            title=request.title,
            profile=request.profile,
            note=note,
            papers=not no_papers,
            offline=offline,
        )
        number = Queue(lab.db_path).add(item)
        _echo(f"the lab is busy: approval queued as {number}; 'adsl work' continues it")
        return
    _show(done)
    _start_again(lab, done)
    if done.status is Status.FAILED:
        raise typer.Exit(1)


@app.command(name="queue")
def show_queue(
    cancel: Annotated[int | None, typer.Option(help="Cancel this pending request.")] = None,
) -> None:
    """Show the requests waiting for 'adsl work'."""
    from adsl.orchestration.queue import Queue

    requests = Queue(_lab().db_path)
    if cancel is not None and not requests.cancel(cancel):
        raise _fail(f"request {cancel} is not pending")
    for row in requests.rows():
        text = (
            f"{row['id']:>4}  {row['status']:<12} {row['kind']:<8} {row['investigation_id']}  {row['title']}"
        )
        _echo(text + (f"  ({row['message']})" if row["message"] else ""))


# Fewer calls than this cannot carry a new request to a reviewed verdict.
CALLS_TO_START = 4
CAP_POLL_SECONDS = 30


@app.command()
def work(
    watch: Annotated[
        bool, typer.Option("--watch", help="Keep waiting for new requests, and for the quota, until Ctrl+C.")
    ] = False,
    pace: Annotated[
        float,
        typer.Option(min=0, max=60, help="Seconds per canned reply of offline requests, to watch them."),
    ] = 0,
) -> None:
    """Run the queued requests one after another, within tonight's caps."""
    from adsl.orchestration.lock import LabBusyError, investigation_lock
    from adsl.orchestration.queue import Queue

    lab = _lab()
    requests = Queue(lab.db_path)
    try:
        with investigation_lock(lab.runtime, "worker"):
            _work(lab, requests, watch, pace)
    except LabBusyError as exc:
        raise _fail(exc) from None
    except KeyboardInterrupt:
        _echo("stopped")


def _work(lab: Lab, requests, watch: bool, pace: float = 0, poll_seconds: float = 2) -> None:
    from adsl.orchestration.lock import LabBusyError
    from adsl.orchestration.queue import RunItem

    told, cut = None, requests.cut_short()
    while True:
        late = bool(cut)  # a worker died while it ran this one
        claimed = cut.pop(0) if late else requests.claim()
        if claimed is None:
            if not watch:
                _echo("the queue is empty")
                return
            time.sleep(poll_seconds)
            continue
        number, item = claimed
        if not item.offline and (cap := _cap_reached(lab)):
            if late:
                cut.insert(0, claimed)
            else:
                requests.finish(number, "pending")
            if not watch:
                _echo(f"{cap}; the remaining requests stay queued")
                return
            if cap != told:
                _echo(f"{cap}; waiting for it to come back (Ctrl+C to stop)")
            told = cap
            time.sleep(max(poll_seconds, CAP_POLL_SECONDS))
            continue
        told = None
        run = isinstance(item, RunItem)
        _echo(f"--- request {number}: {item.request.title if run else 'approval of ' + item.title}")

        def action(engine, item=item, run=run, late=late):
            if late and (left := _left_by_a_dead_worker(lab, item)):
                if left.status is Status.RUNNING:
                    _echo("its process had ended: the work goes on")
                    return engine.resume(str(left.request.investigation_id))
                if run or left.status is not Status.AWAITING_APPROVAL:
                    return left  # it had ended; only the queue did not know
            if run:
                return engine.start(item.request, item.manual, item.variants, item.earlier)
            return engine.approve(item.investigation_id, item.note, item.papers, item.seen)

        try:
            profile = item.request.profile if run else item.profile
            with awake():
                state = _attempt(lab, profile, item.offline, action, pace, patient=watch)
        except Refused as exc:
            requests.finish(number, "failed", str(exc))
            _echo(f"error: {exc}", err=True)
            continue
        except LabBusyError as exc:
            if late:
                cut.insert(0, claimed)
            else:
                requests.finish(number, "pending")
            if not watch:
                raise _fail(f"{exc}; the queue is unchanged") from None
            time.sleep(poll_seconds)
            continue
        except BaseException:
            requests.finish(number, "interrupted")
            raise
        requests.finish(number, "done", str(state.status))
        _show(state)
        _start_again(lab, state)


def _left_by_a_dead_worker(lab: Lab, item) -> InvestigationState | None:
    """The investigation of a request, or None if the worker died before creating it."""
    from adsl.orchestration.queue import RunItem
    from adsl.orchestration.store import Store

    key = str(item.request.investigation_id) if isinstance(item, RunItem) else item.investigation_id
    try:
        return Store(lab.db_path).load(key)
    except KeyError:
        return None


def _cap_reached(lab: Lab) -> str | None:
    from adsl.llm.ledger import Ledger

    ledger, backend = Ledger(lab.db_path, lab.llm.quota, lab.settings.timezone), lab.llm.backend
    if ledger.remaining_calls("", CALLS_TO_START, backend) < CALLS_TO_START:
        return "tonight's model calls are used up"
    if ledger.last_status(backend) == "quota_exhausted":
        return "the subscription's quota is exhausted"
    if ledger.seconds_used(ledger.night, backend) >= lab.llm.quota.max_wall_clock_minutes_per_night * 60:
        return "tonight's run time is used up"
    return None


def _load(lab: Lab, investigation_id: str) -> InvestigationState:
    from adsl.orchestration.store import Store

    try:
        return Store(lab.db_path).load(investigation_id)
    except KeyError as exc:
        raise _fail(exc.args[0]) from None


@app.command()
def status(investigation_id: Annotated[str | None, typer.Argument()] = None) -> None:
    """Show one investigation, or list recent ones."""
    from adsl.orchestration.engine import recover_interrupted
    from adsl.orchestration.lock import LabBusyError, investigation_lock
    from adsl.orchestration.store import Store

    lab = _lab()
    store = Store(lab.db_path)
    try:
        with investigation_lock(lab.runtime):
            recover_interrupted(store)
    except LabBusyError:
        pass  # a live run owns the lock, so nothing is orphaned
    if investigation_id:
        _show(_load(lab, investigation_id))
        return
    for row in store.recent():
        _echo(f"{row['id']}  {row['status']:<18} {row['updated_at'][:19]}")


@app.command()
def report(investigation_id: str) -> None:
    """Print the path of the report."""
    state = _load(_lab(), investigation_id)
    if not state.report_path or not Path(state.report_path).is_file():
        raise _fail(f"no report available; status is {state.status}")
    _echo(state.report_path)


@app.command()
def quota() -> None:
    """Show tonight's model calls and run time against the caps."""
    from adsl.llm.ledger import Ledger

    lab = _lab()
    caps = lab.llm.quota
    summary = Ledger(lab.db_path, caps, lab.settings.timezone).nightly_summary()
    _echo(f"night of {summary['night']}")
    for row in summary["calls"]:
        _echo(
            f"  {row['backend']}  {row['model']}  {row['status']}: "
            f"{row['calls']} calls, {row['seconds']:.0f} s"
        )
    for backend, seconds in summary["run_seconds"].items():
        _echo(f"  {backend}  run time: {seconds / 60:.1f} min")
    _echo(
        f"caps per backend: {caps.max_calls_per_night} calls, {caps.max_wall_clock_minutes_per_night:g} min"
    )


class TokenGroup(StrEnum):
    night = "night"
    investigation = "investigation"
    stage = "stage"
    model = "model"


@app.command()
def tokens(
    by: Annotated[TokenGroup, typer.Option(help="How to add them up.")] = TokenGroup.night,
    nights: Annotated[int, typer.Option(min=1, max=3650, help="How far back to look.")] = 30,
    csv: Annotated[Path | None, typer.Option(help="Also save one row per call in this new file.")] = None,
) -> None:
    """Show the tokens used by real model calls. Makes no model call."""
    from csv import DictWriter

    from adsl.dashboard import data

    lab = _lab()
    found = data.tokens(lab, nights)
    _echo(f"since the night of {found['since']}")
    _echo(f"{'calls':>7} {'input':>12} {'output':>12}  {by.value}")
    total = found["total"] or {"calls": 0, "input": 0, "output": 0, "unknown": 0}
    for row in [*found["by"][by.value], total | {"name": "total"}]:
        _echo(f"{row['calls']:>7} {row['input']:>12,} {row['output']:>12,}  {row['name']}")
    if total["unknown"]:
        _echo(f"{total['unknown']} calls did not report their tokens, so real use may be higher")
    if csv:
        rows = data.token_calls(lab, nights)
        if not rows:
            raise _fail("there are no calls to save")
        try:
            with csv.open("x", encoding="utf-8-sig", newline="") as file:
                writer = DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        except OSError as exc:
            raise _fail(f"cannot write {csv}: {exc}") from exc
        _echo(f"saved {len(rows)} calls: {csv}")


@app.command()
def check_data(
    dataset: Annotated[list[Path], typer.Option(help="Parquet file; repeat for every part.")],
    target: Annotated[str | None, typer.Option(help="Column you want to predict.")] = None,
    time_column: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Report data problems before running anything. Makes no model call and writes nothing."""
    import pandas as pd

    from adsl.jobs.data_quality import quality_warnings

    try:
        table = pd.concat([pd.read_parquet(path) for path in dataset], ignore_index=True)
        missing = [c for c in (target, time_column) if c and c not in table.columns]
        if missing:
            raise ValueError(f"columns not in the table: {missing}")
        warnings = quality_warnings(table, target, time_column)
    except (OSError, ValueError) as exc:
        raise _fail(exc) from None
    _echo(f"{len(table)} rows, {len(table.columns)} columns")
    for warning in warnings:
        _echo(f"warning: {warning}")
    if not warnings:
        _echo("no problems found")


@app.command()
def eda(
    dataset: Annotated[list[Path], typer.Option(help="Parquet file; repeat for every part.")],
    target: Annotated[str, typer.Option(help="Column you want to predict.")],
    time_column: Annotated[str, typer.Option()],
) -> None:
    """Explore a table and write a report. Makes no model call."""
    from datetime import datetime

    import pandas as pd

    from adsl.eda import write_eda
    from adsl.eda_analysis import analyze

    lab = _lab()
    try:
        table = pd.concat([pd.read_parquet(path) for path in dataset], ignore_index=True)
        report = analyze(table, target, time_column, datetime.now())
        directory = write_eda(lab.reports, report, lab.settings.language)
    except (OSError, ValueError) as exc:
        raise _fail(exc) from None
    _echo(f"report:    {directory / 'report.md'}")
    _echo("dashboard: adsl ui, then 'Data exploration'")
    if report.exclude:
        names = ", ".join("'" + e.name.replace("'", "''") + "'" for e in report.exclude)
        _echo(f"suggested for the design file (review first):\nexclude: [{names}]")


@app.command()
def doctor() -> None:
    """Check the installation. Makes no model call."""
    from adsl.execution.paths import writable_by_others
    from adsl.execution.registry import JobRegistry
    from adsl.llm import claude_cli
    from adsl.tracking.mlflow_client import Tracker

    lab = _lab()
    failures = 0

    def check(name: str, probe) -> None:
        nonlocal failures
        try:
            _echo(f"[ok]   {name}: {probe()}")
        except Exception as exc:
            failures += 1
            _echo(f"[FAIL] {name}: {exc}")

    def python() -> str:
        if not (3, 11) <= sys.version_info[:2] < (3, 13):
            raise RuntimeError(f"unsupported version {sys.version.split()[0]}")
        return sys.version.split()[0]

    def directories() -> str:
        lab.make_dirs()
        for path in (lab.runtime, lab.workspaces, lab.reports):
            probe = path / ".write_probe"
            probe.write_text("")
            probe.unlink()
        return "writable"

    def ram() -> str:
        free = psutil.virtual_memory().available // 2**20
        if free < lab.execution.min_free_ram_mb:
            raise RuntimeError(f"{free} MB free; jobs need {lab.execution.min_free_ram_mb} MB")
        return f"{free} MB free"

    def claude() -> str:
        """--help and --version only: they do not contact a model."""
        settings = lab.llm.claude_cli
        exe = claude_cli.resolve_executable(settings.executable)
        env, cwd = claude_cli.build_env(settings.config_dir), lab.runtime / "claude_cwd"
        _, text, _ = claude_cli.run_isolated([str(exe), "-p", "--help"], env, cwd, "", 60)
        wanted = [f for f in (*claude_cli.BASE_FLAGS, *claude_cli.VALUE_FLAGS) if f.startswith("--")]
        missing = [flag for flag in wanted if flag not in text]
        if missing:
            raise RuntimeError(f"{exe} does not document {missing}")
        if not (Path(env["CLAUDE_CONFIG_DIR"]) / ".credentials.json").is_file():
            raise RuntimeError(f"no login found in {env['CLAUDE_CONFIG_DIR']}")
        return f"{exe} supports all required flags; login file present (not verified)"

    check("python", python)
    check("directories", directories)
    if others := writable_by_others(lab.home):
        names = ", ".join(others)
        _echo(f"[WARN] {lab.home} can be changed by other accounts ({names}): see README, Security notes")
    check("free RAM", ram)
    check("mlflow", lambda: Tracker(lab).check())
    for path in sorted((lab.home / "config" / "profiles").glob("*.yaml")):
        check(
            f"profile {path.stem}",
            lambda p=path: ", ".join(JobRegistry.for_profile(lab.profile(p.stem)).names),
        )
    if lab.llm.backend == "claude_cli":
        check("claude cli", claude)
    _echo(f"[info] real model calls authorized: {lab.llm.real_calls_authorized}")
    if failures:
        raise typer.Exit(1)


@app.command()
def mlflow_ui() -> None:
    """Print the address of your MLflow server, or the command that opens the local file."""
    from adsl.tracking.mlflow_client import TrackingUnavailable, check_server

    try:
        uri = check_server(_lab().tracking_uri)
        _echo(uri if uri.startswith("http") else f'mlflow ui --backend-store-uri "{uri}"')
    except TrackingUnavailable as exc:
        raise _fail(exc) from None


@app.command()
def ui(
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port on 127.0.0.1.")] = 8765,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Only print the address.")] = False,
    allow_approve: Annotated[
        bool, typer.Option("--allow-approve", help="Let the page approve, with a key made for this session.")
    ] = False,
) -> None:
    """Show investigations in a local web page. It only reads, unless you allow approvals."""
    import secrets

    from adsl.dashboard.server import DashboardServer

    lab = _lab()
    try:
        server = DashboardServer(lab, port, secrets.token_urlsafe(32) if allow_approve else None)
    except OSError:
        raise _fail(f"port {port} is in use or not available; choose another with --port") from None
    with server:
        address = server.url + (f"#key={server.key}" if server.key else "")
        _echo(f"dashboard: {address}  (Ctrl+C to stop)")
        if server.key:
            _echo("this address can approve investigations: do not share it")
            _echo("approvals join the queue; keep 'adsl work --watch' running in another terminal")
        if not no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            _echo("stopped")


RETRY_SECONDS = 60


@app.command()
def serve(
    port: Annotated[int, typer.Option(min=1, max=65535, help="Port on 127.0.0.1.")] = 8765,
    log: Annotated[bool, typer.Option("--log", help="Write to runtime/service.log, not here.")] = False,
) -> None:
    """The whole lab in one process: the page, and the worker that runs the queue."""
    import threading
    import traceback
    from datetime import datetime

    from adsl import service
    from adsl.dashboard.server import DashboardServer
    from adsl.orchestration.lock import LabBusyError, investigation_lock
    from adsl.orchestration.queue import Queue

    lab = _lab()
    lab.make_dirs()
    if log:
        service.write_to_log(lab.runtime)
    try:
        with investigation_lock(lab.runtime, "worker"), DashboardServer(lab, port) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            _echo(f"{datetime.now():%Y-%m-%d %H:%M} the lab is open: {server.url}")
            try:
                while True:
                    try:
                        _work(lab, Queue(lab.db_path), watch=True)
                    except Exception:  # one request must not close the lab
                        traceback.print_exc()
                        time.sleep(RETRY_SECONDS)
            finally:
                server.shutdown()
    except LabBusyError as exc:
        raise _fail(exc) from None
    except OSError as exc:
        raise _fail(f"port {port} is in use or not available: {exc}") from None
    except KeyboardInterrupt:
        _echo("stopped")


class Action(StrEnum):
    install = "install"
    status = "status"
    start = "start"
    stop = "stop"
    remove = "remove"


@app.command(name="service")
def control_service(
    action: Action,
    port: Annotated[int, typer.Option(min=1, max=65535, help="Of the page, with install.")] = 8765,
) -> None:
    """Keep the lab open from the moment you sign in, without windows (a scheduled task of Windows)."""
    from adsl import service
    from adsl.orchestration.lock import held

    lab = _lab()
    try:
        if action is Action.install:
            if held(lab.runtime, "worker") and not service.show():
                raise service.ServiceError("close 'adsl work' or 'adsl serve' first")
            service.install(lab.home, port)
            service.start()
        elif action is Action.start:
            service.start()
        elif action is Action.stop:
            service.stop(lab.home)
        elif action is Action.remove:
            service.remove(lab.home)
        now = service.show()
    except service.ServiceError as exc:
        raise _fail(exc) from None
    if not now:
        _echo("not installed: 'adsl service install'")
        return
    _echo(f"task:    {service.TASK}, {now['state']}")
    _echo(f"lab:     {now['folder']}")
    if action not in (Action.install, Action.start):
        _echo(f"worker:  {'open' if held(lab.runtime, 'worker') else 'closed'}")
        _echo(f"page:    {'answers' if service.answers(port) else 'no answer'} on http://127.0.0.1:{port}/")
    _echo(f"log:     {lab.runtime / service.LOG}")


if __name__ == "__main__":
    app()
