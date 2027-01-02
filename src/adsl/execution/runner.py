"""Runs one registered job in a spawned child process, supervised from the parent."""

from __future__ import annotations

import hashlib
import inspect
import math
import multiprocessing
import platform
import shutil
import threading
import time
from datetime import UTC, datetime
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import psutil

from adsl.config import ExecutionConfig
from adsl.contracts.experiment import ExperimentJob
from adsl.contracts.result import ExperimentResult
from adsl.execution.child import child_main
from adsl.execution.job_types import JobType
from adsl.execution.paths import PathPolicyError, resolve_artifact, resolve_dataset, sha256_file
from adsl.execution.registry import JobRegistry, RegistryError
from adsl.redaction import redact

MB = 1024 * 1024
RESULT_FILE = "result.json"


class JobRunner:
    def __init__(
        self, registry: JobRegistry, config: ExecutionConfig, data_roots: list[str], *, again: bool = False
    ) -> None:
        """again: a job that was cut short runs from the start, in place of what it left."""
        self.registry = registry
        self.config = config
        self.data_roots = data_roots
        self.again = again
        self.cancelled = threading.Event()  # set it to make every running job end soon

    def run(self, job: ExperimentJob, work_dir: Path, threads: int | None = None) -> ExperimentResult:
        """Safe to call from several threads. `threads` is this job's share of the CPU limit."""
        started = datetime.now(UTC)
        if self.again and work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True, exist_ok=False)
        work_dir = work_dir.resolve()

        def finish(status: str, **extra) -> ExperimentResult:
            if extra.get("error"):
                extra["error"] = redact(extra["error"])
            result = ExperimentResult(
                experiment_id=job.experiment_id,
                status=status,
                started_at=started,
                finished_at=datetime.now(UTC),
                parameters=job.parameters,
                random_seed=job.random_seed,
                work_dir=str(work_dir),
                environment_info=environment_info(),
                holdout_measured=job.score_holdout,
                **extra,
            )
            (work_dir / RESULT_FILE).write_text(result.model_dump_json(indent=2), encoding="utf-8")
            return result

        def reject(kind: str, exc: object) -> ExperimentResult:
            return finish("rejected", error_kind=kind, error=str(exc), code_revision="not executed")

        try:
            job_type = self.registry.get(job.job_type)
            params = self.registry.validate_params(job.job_type, job.parameters)
            datasets = [resolve_dataset(d, self.data_roots) for d in job.datasets]
            if job_type.requires_data and not datasets:
                raise PathPolicyError(f"{job_type.name} requires a dataset")
        except (RegistryError, PathPolicyError, ValueError) as exc:
            return reject("policy", exc)

        if not self.enough_memory():
            free_mb = psutil.virtual_memory().available / MB
            return reject("resources", f"{free_mb:.0f} MB RAM free, {self.config.min_free_ram_mb} required")

        revision = code_revision(job_type)
        input_hashes = {path: sha256_file(path) for path in datasets}
        kind, value, peak = self._supervise(
            job,
            job_type,
            params.model_dump_json(),
            datasets,
            work_dir,
            threads or self.config.max_cpu_threads,
        )
        common = {"code_revision": revision, "peak_memory_mb": round(peak, 1)}

        changed = [str(p) for p, digest in input_hashes.items() if not p.exists() or sha256_file(p) != digest]
        if changed:
            return finish("failed", error_kind="policy", error=f"job altered its inputs: {changed}", **common)
        if kind != "ok":
            return finish("failed", error_kind=kind, error=str(value), **common)

        try:
            expected = set(job_type.metrics)
            if not job.score_holdout:
                expected -= job_type.holdout_metrics
            missing = expected - set(value["metrics"])
            undeclared = set(value["metrics"]) - expected
            if missing or undeclared:
                raise ValueError(
                    f"metrics mismatch: missing {sorted(missing)}, undeclared {sorted(undeclared)}"
                )
            bad = [k for k, v in value["metrics"].items() if not math.isfinite(v)]
            if bad:
                raise ValueError(f"non-finite metrics: {bad}")
            artifacts = {a: sha256_file(resolve_artifact(a, work_dir)) for a in value["artifacts"]}
        except (ValueError, PathPolicyError) as exc:
            return finish("failed", error_kind="invalid_output", error=str(exc), **common)

        dataset_hash = value["dataset_hash"]
        if input_hashes:
            dataset_hash = hashlib.sha256("".join(input_hashes.values()).encode()).hexdigest()
        return finish(
            "succeeded",
            metrics=value["metrics"],
            artifacts=artifacts,
            dataset_hash=dataset_hash,
            summary=redact(value["summary"]),
            **common,
        )

    def enough_memory(self) -> bool:
        return psutil.virtual_memory().available / MB >= self.config.min_free_ram_mb

    def _supervise(
        self,
        job: ExperimentJob,
        job_type: JobType,
        params_json: str,
        datasets: list[Path],
        work_dir: Path,
        threads: int,
    ) -> tuple[str, object, float]:
        """Return (outcome, payload or error, peak MB). The child tree is always gone afterwards."""
        context = multiprocessing.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=child_main,
            args=(
                sender,
                job_type.run.__module__,
                job_type.run.__name__,
                params_json,
                job.random_seed,
                str(work_dir),
                [str(d) for d in datasets],
                threads,
                job.score_holdout,
            ),
            daemon=True,
        )
        deadline = time.monotonic() + job.timeout_seconds
        peak = 0.0
        process.start()
        sender.close()  # so that a dead child shows up as EOF
        try:
            tree = psutil.Process(process.pid)
        except psutil.NoSuchProcess:
            tree = None
        try:
            while True:
                wait = min(self.config.poll_interval_seconds, max(0, deadline - time.monotonic()))
                try:  # on Windows a dead child can surface in poll() as well as in recv()
                    message = receiver.recv() if receiver.poll(wait) else None
                except (EOFError, OSError):
                    process.join(5)
                    return "crash", f"child exited without a result (exit code {process.exitcode})", peak
                if message is not None:
                    status, value = message
                    return ("ok" if status == "ok" else "crash"), value, peak
                if self.cancelled.is_set():
                    return "crash", "cancelled", peak
                used = _tree_rss_mb(tree)
                peak = max(peak, used)
                if used > job.memory_limit_mb:
                    return "memory", f"used {used:.0f} MB, limit {job.memory_limit_mb} MB", peak
                free = psutil.virtual_memory().available / MB
                if free < self.config.critical_free_ram_mb:
                    return "memory", f"system RAM critically low: {free:.0f} MB free", peak
                if time.monotonic() >= deadline:
                    return "timeout", f"exceeded {job.timeout_seconds:.0f} s", peak
        finally:
            receiver.close()
            _reap(process, tree)


def _tree_rss_mb(root: psutil.Process | None) -> float:
    if root is None:
        return 0.0
    total = 0
    try:
        members = [root, *root.children(recursive=True)]
    except psutil.Error:
        return 0.0
    for member in members:
        try:
            total += member.memory_info().rss
        except psutil.Error:
            continue
    return total / MB


def _reap(process, tree: psutil.Process | None) -> None:
    try:
        children = tree.children(recursive=True) if tree else []
    except psutil.Error:
        children = []
    process.join(2)
    if process.is_alive():
        process.kill()
    for child in children:
        try:
            child.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(children, timeout=5)
    process.join(5)


def code_revision(job_type: JobType) -> str:
    """Hash of the ADSL sources plus the job's own module: identifies the exact code that ran."""
    digest = hashlib.sha256()
    package = Path(__file__).resolve().parents[1]
    sources = sorted(package.rglob("*.py"))
    module_file = inspect.getsourcefile(job_type.run)
    if module_file and Path(module_file).resolve() not in sources:
        sources.append(Path(module_file).resolve())
    for source in sources:
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return f"src-sha256:{digest.hexdigest()[:16]}"


@cache
def environment_info() -> dict[str, str]:
    info = {"python": platform.python_version(), "os": platform.platform()}
    for package in ("adsl", "numpy", "scikit-learn", "mlflow", "pydantic"):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = "not installed"
    return info
