import _winapi
import math
import time
import uuid

import psutil
import pytest

import job_plugin
from adsl.config import Profile
from adsl.contracts.experiment import ExperimentJob
from adsl.execution.evaluator import reproduced
from adsl.execution.paths import PathPolicyError, resolve_dataset, resolve_inside
from adsl.execution.registry import JobRegistry, RegistryError
from adsl.execution.runner import JobRunner
from adsl.orchestration.lock import LabBusyError, investigation_lock


@pytest.fixture
def execute(lab, tmp_path):
    def run(job_type, *, data_roots=(), config=None, **overrides):
        registry = JobRegistry(job_plugin.JOB_TYPES)
        registry.register(JobRegistry.for_profile(lab.profile("demo")).get("synthetic_regression"))
        fields = dict(
            investigation_id=uuid.uuid4(),
            job_type=job_type,
            hypothesis="h",
            objective_metric="score",
            timeout_seconds=90,
            memory_limit_mb=2000,
            random_seed=7,
        )
        job = ExperimentJob(**(fields | overrides))
        runner = JobRunner(registry, config or lab.execution, list(data_roots))
        return runner.run(job, tmp_path / "ws" / str(job.experiment_id))

    return run


def test_synthetic_regression_is_finite_and_reproducible(execute):
    params = {"n_samples": 300, "n_estimators": 20}
    first = execute("synthetic_regression", parameters=params)
    second = execute("synthetic_regression", parameters=params)
    other = execute("synthetic_regression", parameters=params, random_seed=8)
    assert first.status == "succeeded", first.error
    assert all(math.isfinite(first.metrics[m]) for m in ("rmse", "mae", "r2"))
    assert first.metrics["rmse"] < first.metrics["baseline_rmse"]
    assert set(first.artifacts) == {"validation_predictions.csv", "metrics.json"}
    assert reproduced(first, second, 1e-6)
    assert not reproduced(first, other, 1e-6)


def test_timeout_kills_the_whole_tree(execute, tmp_path):
    started = time.monotonic()
    result = execute("sleeper", timeout_seconds=6)
    assert (result.status, result.error_kind) == ("failed", "timeout")
    assert time.monotonic() - started < 30
    pids = next((tmp_path / "ws").glob("*/pid.txt")).read_text().split()
    assert len(pids) == 2
    assert not any(psutil.pid_exists(int(pid)) for pid in pids)


def test_memory_limit(execute):
    result = execute("hog", memory_limit_mb=300)
    assert (result.status, result.error_kind) == ("failed", "memory")
    assert result.peak_memory_mb > 300


def test_ram_preflight(execute, lab):
    config = lab.execution.model_copy(update={"min_free_ram_mb": 10**9})
    result = execute("environment", config=config)
    assert (result.status, result.error_kind) == ("rejected", "resources")


def test_crash_and_exception_are_failures(execute):
    crashed = execute("hard_exit")
    assert (crashed.status, crashed.error_kind) == ("failed", "crash")
    raised = execute("raises")
    assert raised.error_kind == "crash"
    assert "boom" in raised.error and "abcdefghij" not in raised.error


def test_invalid_outputs_are_failures(execute):
    assert execute("nan_metric").error_kind == "invalid_output"
    assert execute("escaping_artifact").error_kind == "invalid_output"


def test_job_environment_has_no_claude_variables(execute, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "x")
    assert execute("environment").metrics == {"score": 0.0}


def test_datasets_must_be_inside_roots_and_unchanged(execute, tmp_path):
    root = tmp_path / "roots"
    root.mkdir()
    data = root / "d.csv"
    data.write_text("abcd")
    assert execute("reads_data", datasets=[str(data)]).error_kind == "policy"
    assert execute("reads_data").error_kind == "policy"
    allowed = execute("reads_data", datasets=[str(data)], data_roots=[str(root)])
    assert allowed.metrics == {"score": 4.0} and allowed.dataset_hash
    tampered = execute("tampers", datasets=[str(data)], data_roots=[str(root)])
    assert (tampered.status, tampered.error_kind) == ("failed", "policy")


def test_unregistered_types_and_bad_params_are_rejected(execute):
    assert execute("shell").status == "rejected"
    assert execute("synthetic_regression", parameters={"command": "dir"}).status == "rejected"
    assert execute("synthetic_regression", parameters={"n_samples": 10**9}).status == "rejected"


def test_path_policy(tmp_path):
    root, outside = tmp_path / "root", tmp_path / "root-sibling"
    root.mkdir()
    outside.mkdir()
    (outside / "f.csv").write_text("x")
    _winapi.CreateJunction(str(outside), str(root / "link"))
    for bad in (outside / "f.csv", root / "link" / "f.csv", root / ".." / "root-sibling" / "f.csv", "f.csv"):
        with pytest.raises(PathPolicyError):
            resolve_inside(bad, [root])
    with pytest.raises(PathPolicyError):
        resolve_dataset(str(root), [str(root)])


def test_profile_controls_which_jobs_exist():
    profile = Profile(name="p", plugins=["job_plugin"], job_types=["reads_data"])
    assert JobRegistry.for_profile(profile).names == ["reads_data"]
    with pytest.raises(RegistryError):
        JobRegistry.for_profile(Profile(name="p", job_types=["reads_data"]))


def test_lock_is_exclusive_and_released_after_errors(tmp_path):
    with pytest.raises(RuntimeError), investigation_lock(tmp_path):
        with pytest.raises(LabBusyError), investigation_lock(tmp_path):
            pass
        raise RuntimeError
    with investigation_lock(tmp_path):
        pass
