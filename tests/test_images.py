"""Labelled images: reading, measuring, training and a whole investigation."""

import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from adsl.config import new_profile
from adsl.contracts.investigation import InvestigationRequest, Status
from adsl.contracts.llm import ExperimentDesign
from adsl.execution.job_types import JobContext
from adsl.jobs import _images, image_profile
from adsl.jobs.image_classification import JOB, LIMIT_GMAC, Params, check, cost
from adsl.llm.fake import FakeBackend
from adsl.orchestration.engine import Engine

torch = pytest.importorskip("torch")
SIDE = 12
SMALL = {"channels": [8], "dense": [16], "epochs": 4, "batch_size": 32, "learning_rate": 0.02}


def bars(n=600, seed=0):
    """Vertical, horizontal and diagonal strokes anywhere in the image."""
    rng = np.random.default_rng(seed)
    images, labels = rng.integers(0, 40, (n, SIDE, SIDE), dtype="uint8"), np.arange(n) % 3
    for image, label in zip(images, labels, strict=True):
        at = rng.integers(2, SIDE - 2)
        if label == 0:
            image[:, at] = 230
        elif label == 1:
            image[at] = 230
        else:
            image[np.arange(SIDE), (np.arange(SIDE) + at) % SIDE] = 230
    return images, labels


@pytest.fixture
def run(tmp_path):
    def go(job=JOB, holdout=False, arrays=None, path=None, **params):
        if path is None:
            path = tmp_path / "images.npz"
            images, labels = bars()
            np.savez(path, **({"images": images, "labels": labels} | (arrays or {})))
        ctx = JobContext(job.params_model(**params), 1, tmp_path, (path,), holdout)
        return job.run(ctx)

    go.read = lambda name: json.loads((tmp_path / name).read_text(encoding="utf-8"))
    return go


def test_a_network_learns_and_can_be_repeated(run):
    done = run(**SMALL, holdout=True, augment={"shift": 0.1})
    assert done.metrics["accuracy"] > 0.9 > done.metrics["baseline_accuracy"] + 0.4
    assert set(done.metrics) == set(JOB.metrics)
    assert run(**SMALL, holdout=True, augment={"shift": 0.1}).metrics == done.metrics
    assert "holdout_accuracy" not in run(**SMALL).metrics


def test_the_threads_do_not_change_the_result(run):
    images, labels = bars(1500)
    big = SMALL | {"channels": [16, 32], "epochs": 2, "arrays": {"images": images, "labels": labels}}
    before, found = torch.get_num_threads(), []
    try:
        for threads in (1, 4):
            torch.set_num_threads(threads)
            found.append(run(**big).metrics)
    finally:
        torch.set_num_threads(before)
    assert found[0] == found[1]


@pytest.mark.parametrize(
    "params",
    [
        {"model": "linear"},
        {"model": "mlp", "dropout": 0.2, "label_smoothing": 0.1},
        {"residual": True, "convolutions": 2, "pool": "average", "average_weights": True, "balanced": True},
        {"batch_norm": False, "kernel": 5, "image_size": 8, "drop_duplicates": True, "drop_blank": True},
        {"augment": {"rotate": 10, "zoom": 0.1, "shear": 0.1, "flip": True, "erase": 0.3, "brightness": 0.1}},
        {"grid": {"learning_rate": [0.001, 0.02]}, "validation_periods": 2},
    ],
)
def test_every_choice_runs(run, params):
    done = run(**(SMALL | {"epochs": 1} | params))
    assert np.isfinite(done.metrics["log_loss"])
    assert ("grid search of 2" in done.summary) == ("grid" in params)


def test_the_augmentation_does_what_it_says():
    from adsl.jobs._image_fit import changed
    from adsl.jobs.image_classification import Augment

    x = torch.zeros(64, 1, SIDE, SIDE)
    x[:, :, 5, 2] = 1
    dice = torch.Generator().manual_seed(0)
    flipped = changed(x, Augment(flip=True), dice)
    assert {int(i) for i in flipped[:, 0, 5].argmax(dim=1)} == {2, SIDE - 3}
    moved = changed(x, Augment(shift=0.2), dice)
    assert moved.shape == x.shape and not torch.equal(moved, x)
    assert (changed(torch.ones(4, 1, SIDE, SIDE), Augment(erase=0.5), dice) == 0).sum() == 4 * 36


def test_a_split_that_comes_with_the_data_is_respected(run, tmp_path):
    images, labels = bars()
    split = np.repeat([0, 1, 2], [400, 100, 100])
    done = run(**SMALL, arrays={"split": split}, holdout=True)
    assert "400 train / 100 validation / 100 holdout" in done.summary
    spoiled = images.copy()
    spoiled[split == 2] = 0
    run(image_profile.JOB)
    run(image_profile.JOB, arrays={"split": split})
    before = run.read("facts.json")
    run(image_profile.JOB, arrays={"split": split, "images": spoiled})
    assert run.read("facts.json") == before  # nobody looked at the holdout


def test_images_in_folders(run, tmp_path):
    path = tmp_path / "SECRET.zip"
    images, labels = bars(240)
    with zipfile.ZipFile(path, "w") as archive:
        for i, (image, label) in enumerate(zip(images, labels, strict=True)):
            data = io.BytesIO()
            Image.fromarray(image).convert("RGB").save(data, "PNG")
            part = "test" if i >= 180 else "train"
            archive.writestr(f"{part}/SECRET-{label}/{i}.png", data.getvalue())
    ctx = JobContext(Params(), 1, tmp_path, (path,), False)
    found, names, split = _images.load(ctx, 16)
    assert found.shape == (240, 16, 16, 3) and set(names) == {"SECRET-0", "SECRET-1", "SECRET-2"}
    assert (split == 2).sum() == 60
    done = run(**(SMALL | {"epochs": 1}), image_size=12, path=path, validation_fraction=0.3)
    run(image_profile.JOB, path=path, image_size=12, validation_fraction=0.3)
    assert "SECRET" not in done.summary + json.dumps([run.read("facts.json"), run.read("errors.json")])


def test_bad_files_are_explained(run, tmp_path):
    images, labels = bars(90)
    with pytest.raises(ValueError, match="same length"):
        run(arrays={"labels": labels[:5]})
    with pytest.raises(ValueError, match="between 0 and 255"):
        run(arrays={"images": images.astype("float32") - 50, "labels": labels})
    with pytest.raises(ValueError, match="Object arrays|pickle"):
        run(arrays={"labels": labels.astype(object), "images": images})
    other = tmp_path / "a.parquet"
    other.write_bytes(b"x")
    with pytest.raises(ValueError, match=".npz or .zip"):
        run(path=other)


def test_the_measurements_find_what_is_wrong(run):
    images, labels = bars()
    images[1] = images[0]  # the same image with two classes
    images[2:6] = 7
    split = np.repeat([0, 1, 2], [400, 100, 100])
    images[450] = images[10]
    run(image_profile.JOB, arrays={"images": images, "labels": labels, "split": split})
    facts = run.read("facts.json")
    assert facts["repeated_images"]["validation_rows_identical_to_a_training_row"] == 1
    assert len(facts["warnings"]) == 3 and "blank" in facts["warnings"][0]
    assert facts["images"]["size"] == [SIDE, SIDE] and facts["target"]["classes"] == 3
    assert facts["relations_with_the_target"][0]["separation"] > 0.5
    ask = {"kind": "correlation", "column": "slant"}
    run(image_profile.JOB, questions=[ask])
    assert run.read("facts.json")[0]["answer"]["separation"] is not None


def test_a_training_that_does_not_fit_is_refused_before_it_starts(run):
    huge = Params(channels=[128, 128], convolutions=3, epochs=60, grid={"dropout": [0, 0.1]})
    assert cost(huge, 28, 1, 50000, 10) > LIMIT_GMAC > cost(Params(), 28, 1, 50000, 10)
    facts = {"images": {"size": [28, 28], "channels": 1, "training": 50000}, "target": {"classes": 10}}
    assert "limit" in check(huge, ["slant"], facts)[0]
    assert "grid" in check(Params(), ["slant"], facts)[0]
    with pytest.raises(ValidationError, match="cannot tune"):
        Params(grid={"channels": [[8], [16]]})


def test_the_team_studies_and_classifies_images(tracked_lab, tmp_path):
    folder = tmp_path / "pictures"
    new_profile(tracked_lab, "pictures", folder, True, "images")
    images, labels = bars()
    np.savez(folder / "bars.npz", images=images, labels=labels)
    manual = ExperimentDesign(
        hypothesis="H",
        rationale="R",
        job_type="image_classification",
        parameters={"model": "linear", "epochs": 1},
        objective_metric="accuracy",
        acceptance_criteria=[{"metric": "accuracy", "op": ">=", "threshold": 0.8}],
    )
    chosen = SMALL | {"model": "cnn", "grid": {"weight_decay": [0, 0.01]}}
    too_big = chosen | {"channels": [128] * 4, "convolutions": 3, "epochs": 60, "kernel": 5}

    def plan(parameters):
        track = {"track": "Net", "hypothesis": "H", "rationale": "R", "parameters": parameters}
        return {"rationale": "R", "tracks": [track]}

    finish = {"summary": "S", "decision": "finish", "chosen_iteration": 2}
    backend = FakeBackend({"plan": [plan(too_big), plan(chosen)], "expert": [finish]})
    engine = Engine(tracked_lab, "pictures", backend)
    request = InvestigationRequest(
        title="T",
        objective="O",
        profile="pictures",
        datasets=[str(folder / "bars.npz")],
        tracks=2,
        consult=False,
        max_llm_calls=20,
    )
    state = engine.start(request, manual)
    assert state.status is Status.AWAITING_APPROVAL, (state.reason, state.errors)
    state = engine.approve(str(state.request.investigation_id))
    assert state.status is Status.ACCEPTED, (state.reason, state.errors, state.exploration.problems)
    assert state.exploration.brief and "worst_classes_recall" in state.failures
    first = next(r.prompt for r in backend.requests if r.stage == "plan")
    assert "training_cost" in first and "slant" in first
