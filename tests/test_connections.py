from datetime import UTC, datetime

import pytest
import yaml
from typer.testing import CliRunner

from adsl.cli import app
from adsl.config import ConfigError, init_home, load_lab, new_profile
from adsl.connections import fetch, load_connections
from adsl.llm.ledger import night_of

SCRIPT = "import sys, pathlib; pathlib.Path(sys.argv[1], sys.argv[2] + '.parquet').write_text(sys.argv[2])"


@pytest.fixture
def connected(lab, tmp_path):
    new_profile(lab, "mine", tmp_path / "data", llm=False)

    def write(**changes):
        entry = {"profile": "mine", "command": ["{python}", "-c", SCRIPT, "{folder}", "{day}"]}
        entry |= {"params": {"day": r"\d{4}-\d{2}-\d{2}"}} | changes
        path = lab.home / "config/connections.yaml"
        path.write_text(yaml.safe_dump({"connections": {"sales": entry}}), encoding="utf-8")
        return lab

    return write


def test_a_fresh_home_needs_no_server_and_no_private_setting(tmp_path):
    init_home(tmp_path)
    lab = load_lab(tmp_path)
    assert lab.tracking_uri == f"sqlite:///{(tmp_path / 'runtime/mlflow.db').as_posix()}"
    assert load_connections(lab) == {}
    assert night_of(datetime.now(UTC), lab.settings.timezone)


def test_fetch_downloads_into_the_profile_and_names_the_new_files(connected, tmp_path):
    lab = connected()
    first = tmp_path / "data/sales/2026-01-01.parquet"
    assert fetch(lab, "sales", {"day": "2026-01-01"}) == [first]
    assert [p.name for p in fetch(lab, "sales", {"day": "2026-01-02"})] == ["2026-01-02.parquet"]


@pytest.mark.parametrize(
    "values", [{}, {"day": "x"}, {"day": "2026-01-01", "more": "1"}, {"day": "2026-01-01\n"}]
)
def test_unexpected_values_never_reach_the_command(connected, tmp_path, values):
    with pytest.raises(ConfigError):
        fetch(connected(), "sales", values)
    assert not (tmp_path / "data/sales").exists()


def test_shell_characters_are_refused_whatever_the_pattern(connected):
    for value in ("a&calc", "--out", "a|b", "%PATH%"):
        with pytest.raises(ConfigError, match="not allowed"):
            fetch(connected(params={"day": ".*"}), "sales", {"day": value})


def test_failures_and_bad_files_are_explained(connected):
    failing = connected(command=["{python}", "-c", "raise SystemExit(3)"], params={})
    with pytest.raises(ConfigError, match="code 3"):
        fetch(failing, "sales", {})
    slow = connected(command=["{python}", "-c", "import time; time.sleep(60)"], params={}, timeout_seconds=1)
    with pytest.raises(ConfigError, match="stopped after 1"):
        fetch(slow, "sales", {})
    with pytest.raises(ConfigError, match="unknown placeholders"):
        load_connections(connected(command=["{python}", "{secret}"]))


def test_new_profile_is_closed_by_default_and_never_overwrites(home, tmp_path, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(home))
    cli = CliRunner()
    command = ["new-profile", "mine", "--data", str(tmp_path / "tables")]
    assert cli.invoke(app, command).exit_code == 0
    profile = load_lab(home).profile("mine")
    assert not profile.data_policy.llm_enabled and profile.approval_required
    assert cli.invoke(app, command).exit_code == 1
    assert "no connections yet" in cli.invoke(app, ["fetch"]).output
