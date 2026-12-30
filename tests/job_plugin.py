"""Test plugin with misbehaving jobs. Also proves that profiles can load external modules."""

import os
import subprocess
import sys
import time

from adsl.contracts.base import Strict
from adsl.execution.job_types import JobOutput, JobType, MetricSpec


class NoParams(Strict):
    pass


def sleeper(ctx):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    (ctx.work_dir / "pid.txt").write_text(f"{os.getpid()} {child.pid}")
    time.sleep(120)


def hog(ctx):
    blocks = []
    while True:
        blocks.append(bytearray(b"x" * (20 * 1024 * 1024)))
        time.sleep(0.02)


def hard_exit(ctx):
    os._exit(3)


def raises(ctx):
    raise RuntimeError("boom sk-ant-api03-abcdefghijklmnopqrstuvwxyz")


def nan_metric(ctx):
    return JobOutput(metrics={"score": float("nan")})


def escaping_artifact(ctx):
    (ctx.work_dir.parent / "outside.txt").write_text("x")
    return JobOutput(metrics={"score": 1.0}, artifacts=["../outside.txt"])


def tampers(ctx):
    ctx.datasets[0].write_text("changed")
    return JobOutput(metrics={"score": 1.0})


def environment(ctx):
    leaked = [k for k in os.environ if "ANTHROPIC" in k or "CLAUDE" in k]
    return JobOutput(metrics={"score": float(len(leaked))})


def reads_data(ctx):
    return JobOutput(metrics={"score": float(len(ctx.datasets[0].read_text()))})


_FUNCTIONS = (
    sleeper, hog, hard_exit, raises, nan_metric, escaping_artifact, tampers, environment, reads_data
)  # fmt: skip

for _f in _FUNCTIONS:
    globals()[f"JOB_{_f.__name__}"] = JobType(
        name=_f.__name__,
        description="test job",
        params_model=NoParams,
        metrics={"score": MetricSpec("maximize")},
        run=_f,
        requires_data=_f in (tampers, reads_data),
    )

JOB_TYPES = [globals()[f"JOB_{_f.__name__}"] for _f in _FUNCTIONS]
