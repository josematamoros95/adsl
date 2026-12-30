from importlib.metadata import entry_points

import pytest
from pydantic import ValidationError

from adsl.config import ConfigError, Profile, init_home, load_lab
from adsl.contracts.experiment import ExperimentJob
from adsl.contracts.investigation import InvestigationRequest
from adsl.contracts.llm import Redesign, Triage
from adsl.execution import registry
from adsl.redaction import redact

JOB = dict(
    investigation_id="00000000-0000-0000-0000-000000000001",
    job_type="synthetic_regression",
    hypothesis="h",
    objective_metric="rmse",
    timeout_seconds=10,
    memory_limit_mb=100,
    random_seed=1,
)


@pytest.mark.parametrize("field", ["command", "python_code", "executable"])
def test_job_has_no_way_to_carry_code(field):
    ExperimentJob(**JOB)
    with pytest.raises(ValidationError):
        ExperimentJob(**JOB, **{field: "whoami"})


def test_inputs_cannot_be_made_writable():
    with pytest.raises(ValidationError):
        ExperimentJob(**JOB, read_only_inputs=False)


def test_request_rejects_unknown_fields_and_credentials():
    base = {"title": "t", "objective": "o", "profile": "demo"}
    InvestigationRequest(**base)
    with pytest.raises(ValidationError):
        InvestigationRequest(**base, extra=1)
    with pytest.raises(ValidationError):
        InvestigationRequest(**{**base, "objective": "use sk-ant-api03-abcdefghijklmnopqrstuvwx"})


def test_redesign_cannot_move_the_goalposts():
    with pytest.raises(ValidationError):
        Redesign(hypothesis="h", rationale="r", parameters={}, acceptance_criteria=[])


def test_non_finite_numbers_are_rejected():
    with pytest.raises(ValidationError):
        Triage(category="exploration", analysis_type="x", confidence=float("nan"))


def test_profile_fails_closed():
    profile = Profile(name="x", job_types=["synthetic_regression"])
    assert not profile.data_policy.llm_enabled
    assert profile.approval_required
    with pytest.raises(ValidationError):
        Profile(name="x", job_types=["a"], data_roots=["C:\\"])


def test_private_profile(lab):
    profile = lab.profile("private")
    assert profile.data_roots == []
    assert not profile.data_policy.llm_enabled
    assert profile.data_policy.allowed_payload == []


def test_init_keeps_existing_files(home, edit_yaml):
    edit_yaml(home / "config/settings.yaml", lab_name="mine")
    assert init_home(home) == []
    assert load_lab(home).settings.lab_name == "mine"


def test_real_calls_are_off_by_default(lab):
    assert lab.llm.real_calls_authorized is False


def test_unknown_profile(lab):
    with pytest.raises(ConfigError):
        lab.profile("../settings")


def test_redaction():
    text = redact("key=sk-ant-api03-abcdefghijklmnopqrstuvwx password: hunter22 ok")
    assert "abcdef" not in text and "hunter22" not in text and text.endswith("ok")


def test_init_asks_for_a_language(tmp_path):
    init_home(tmp_path / "en", language="en")
    init_home(tmp_path / "es")
    assert [load_lab(tmp_path / x).settings.language for x in ("en", "es")] == ["en", "es"]
    with pytest.raises(ConfigError):
        init_home(tmp_path / "xx", language="xx")


def test_a_job_listed_twice_by_an_interrupted_install_is_one_job(lab, monkeypatch):
    twice = [*entry_points(group="adsl.job_types", name="synthetic_regression")][:1] * 2
    monkeypatch.setattr(registry, "entry_points", lambda **_: twice)
    assert list(registry.JobRegistry.for_profile(lab.profile("demo")).names) == ["synthetic_regression"]
