"""Entry point of the job child process. Keep module-level imports light and stdlib-only:
thread limits must be set before numpy is imported."""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
SECRET_MARKERS = ("ANTHROPIC", "CLAUDE", "TOKEN", "SECRET", "PASSWORD", "API_KEY", "CREDENTIAL")


def _exit_with_parent() -> None:
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(70)


def child_main(
    conn: Connection,
    module: str,
    function: str,
    params_json: str,
    seed: int,
    work_dir: str,
    datasets: list[str],
    max_threads: int,
    score_holdout: bool,
) -> None:
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    for name in list(os.environ):
        if any(marker in name.upper() for marker in SECRET_MARKERS):
            del os.environ[name]
    os.environ.update(dict.fromkeys(THREAD_VARS, str(max_threads)))

    log = open(Path(work_dir) / "job.log", "w", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stdout = sys.stderr = log
    try:
        from importlib import import_module

        from adsl.execution.job_types import JobContext, JobOutput

        job_type = _job_type(import_module(module), function)
        output = job_type.run(
            JobContext(
                params=job_type.params_model.model_validate_json(params_json),
                seed=seed,
                work_dir=Path(work_dir),
                datasets=tuple(Path(d) for d in datasets),
                score_holdout=score_holdout,
            )
        )
        if not isinstance(output, JobOutput):
            raise TypeError(f"job returned {type(output).__name__}, expected JobOutput")
        payload = {
            "metrics": {str(k): float(v) for k, v in output.metrics.items()},
            "artifacts": [str(a) for a in output.artifacts],
            "dataset_hash": output.dataset_hash,
            "summary": str(output.summary),
        }
        conn.send(("ok", payload))
    except BaseException as exc:  # reported to the parent, which owns the outcome
        traceback.print_exc(file=log)
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        conn.close()
        log.flush()


def _job_type(module, function: str):
    """The module's own job: it may also import others, whose functions have the same name."""
    from adsl.execution.job_types import JobType

    for value in vars(module).values():
        if isinstance(value, JobType) and value.run is getattr(module, function):
            return value
    raise LookupError(f"{module.__name__} has no job with the function {function}")
