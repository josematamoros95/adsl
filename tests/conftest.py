import shutil

import pytest
import yaml

from adsl import config
from adsl.llm import claude_cli


@pytest.fixture(autouse=True)
def no_real_claude(monkeypatch):
    """No test can locate the real executable, whatever it configures."""

    def blocked(*_args, **_kwargs):
        raise AssertionError("a test tried to locate the real claude executable")

    monkeypatch.setattr(claude_cli, "resolve_executable", blocked)


def use_private_mlflow(home):
    """Tests must never write to the workstation's MLflow server."""
    path = home / "config/settings.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["mlflow"]["tracking_uri"] = f"sqlite:///{(home / 'runtime/mlflow.db').as_posix()}"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


@pytest.fixture(scope="session")
def mlflow_template(tmp_path_factory):
    """One migrated MLflow database per worker; tests copy it instead of migrating again."""
    from adsl.tracking.mlflow_client import Tracker

    home = tmp_path_factory.mktemp("mlflow-template")
    config.init_home(home)
    use_private_mlflow(home)
    Tracker(config.load_lab(home)).client.search_experiments()
    return home / "runtime" / "mlflow.db"


@pytest.fixture
def edit_yaml():
    def edit(path, **changes):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for dotted, value in changes.items():
            node = data
            *parents, last = dotted.split("__")
            for key in parents:
                node = node[key]
            node[last] = value
        path.write_text(yaml.safe_dump(data), encoding="utf-8")

    return edit


@pytest.fixture
def home(tmp_path, edit_yaml):
    config.init_home(tmp_path)
    use_private_mlflow(tmp_path)
    # The suite must not depend on how much RAM the workstation has free right now.
    edit_yaml(tmp_path / "config/execution.yaml", min_free_ram_mb=0, critical_free_ram_mb=0)
    return tmp_path


@pytest.fixture
def lab(home):
    return config.load_lab(home)


@pytest.fixture
def tracked_lab(lab, mlflow_template):
    shutil.copy(mlflow_template, lab.runtime / "mlflow.db")
    return lab
