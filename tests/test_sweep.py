import pytest
import yaml
from typer.testing import CliRunner

from adsl.cli import app
from adsl.contracts.investigation import Status
from adsl.contracts.llm import ExperimentDesign
from adsl.dashboard import data
from adsl.llm.fake import FakeBackend
from adsl.orchestration.engine import Engine, RequestError
from adsl.variants import VariantSpec, expand
from test_end_to_end import WEAK, design, request

BASE = {"n_samples": 400, "n_estimators": 150, "max_depth": 4}


def sweep(lab, grid, base=BASE, threshold=0.6):
    manual = ExperimentDesign.model_validate(design(base, threshold))
    variants = expand(VariantSpec(grid=grid), manual.parameters)
    engine = Engine(lab, "demo", FakeBackend())
    return engine, engine.start(request(max_iterations=len(variants)), manual, variants)


def test_grid_and_sets_are_crossed_and_set_lists_add_to_the_design():
    spec = VariantSpec(grid={"depth": [1, 2]}, sets={"all": {}, "few": {"exclude": ["b*"]}})
    variants = expand(spec, {"exclude": ["a*"]})
    assert [v.name for v in variants] == ["all, depth=1", "all, depth=2", "few, depth=1", "few, depth=2"]
    assert variants[-1].parameters == {"exclude": ["a*", "b*"], "depth": 2}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"grid": {"depth": []}}, "no values"),
        ({"grid": {"depth": [1]}}, "at least two"),
        ({"grid": {"a": list(range(11)), "b": list(range(10))}}, "limit is 100"),
        ({"grid": {"depth": [1, 2]}, "sets": {"s": {"depth": 3}}}, "both in the grid"),
    ],
)
def test_bad_sweeps_are_refused(spec, message):
    with pytest.raises(ValueError, match=message):
        expand(VariantSpec(**spec), {})


def test_only_the_best_variant_is_measured_on_the_holdout(tracked_lab):
    engine, state = sweep(tracked_lab, {"n_estimators": [5, 150], "max_depth": [1, 4]})
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    *tried, final = state.iterations
    assert len(tried) == 4 and final.final and not any(i.final for i in tried)
    assert all("holdout_r2" not in i.result.metrics for i in tried)
    assert not any(i.result.holdout_measured for i in tried)
    best = max(tried, key=lambda i: i.result.metrics["r2"])
    assert final.variant == best.variant
    assert final.result.metrics["r2"] == best.result.metrics["r2"]
    assert "holdout_r2" in final.result.metrics and final.evaluation.checks["reproducible"]
    assert [r.stage for r in engine.backend.requests] == ["critic"]
    assert engine._holdout_uses(state) == {"experiments": 1, "investigations": 1}

    key = str(state.request.investigation_id)
    report = (tracked_lab.reports / key / "report.md").read_text(encoding="utf-8")
    assert "la mejor de 4 variantes" in report and "| Holdout |" in report

    client = engine.tracker.client
    parent = client.get_run(state.mlflow_run_id)
    assert parent.data.tags["winner"] == best.variant
    assert parent.data.metrics["holdout_r2"] == final.result.metrics["holdout_r2"]
    children = client.search_runs(
        [parent.info.experiment_id], f"tags.mlflow.parentRunId = '{state.mlflow_run_id}'"
    )
    assert len(children) == 5
    assert {c.data.tags["variant"] for c in children} == {i.variant for i in tried}
    assert sum("holdout_r2" in c.data.metrics for c in children) == 1

    shown = data.detail(tracked_lab, key)
    assert shown["sweep"]["winner"] == best.variant and len(shown["sweep"]["rows"]) == 4
    assert shown["sweep"]["rows"][0]["value"] == best.result.metrics["r2"]
    assert shown["state"]["max_iterations"] == 5
    (row,) = data.compare(tracked_lab)["runs"]
    assert row["holdout"] == final.result.metrics["holdout_r2"] and row["iterations"] == 4


def test_nothing_touches_the_holdout_when_no_variant_passes(tracked_lab):
    engine, state = sweep(tracked_lab, {"n_estimators": [5, 6]}, WEAK, threshold=0.999)
    assert state.status is Status.REJECTED and "none of the 2 variants" in state.reason
    assert len(state.iterations) == 2 and not any(i.result.holdout_measured for i in state.iterations)
    assert engine._holdout_uses(state) == {"experiments": 0, "investigations": 0}


def test_variants_cannot_change_the_question(tracked_lab):
    with pytest.raises(RequestError, match="cannot change"):
        sweep(tracked_lab, {"noise": [1.0, 50.0]})


def test_repeated_variants_are_refused(tracked_lab):
    with pytest.raises(RequestError, match="repeats"):
        sweep(tracked_lab, {"n_estimators": [50, 50]})


def test_variants_from_a_design_file(tracked_lab, monkeypatch, tmp_path):
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))
    path = tmp_path / "design.yaml"
    content = design(BASE) | {"variants": {"grid": {"max_depth": [2, 4]}}}
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    command = ["run", "Objective", "--profile", "demo", "--design", str(path), "--offline"]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output
    assert "2 variants" in result.output and "final: max_depth=" in result.output
