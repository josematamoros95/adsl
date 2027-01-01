"""The measurements behind image_profile."""

from __future__ import annotations

import numpy as np
import pandas as pd

from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs import _class_profile as study
from adsl.jobs import _classes as classes
from adsl.jobs import _images
from adsl.jobs._table_profile import _columns, _moved, _round, _save, _twins
from adsl.jobs.image_classification import LIMIT_GMAC, Params, cost


def _typical(images: np.ndarray, y: np.ndarray, train: np.ndarray, count: int) -> np.ndarray:
    """The mean image of each class, flat."""
    flat = images.reshape(len(images), -1)
    return np.stack([flat[train & (y == c)].mean(axis=0, dtype="float64") for c in range(count)])


def _nearest(images: np.ndarray, typical: np.ndarray) -> np.ndarray:
    flat = images.reshape(len(images), -1).astype("float32")
    far = (typical**2).sum(axis=1)[None] - 2 * flat @ typical.T.astype("float32")
    return far.argmin(axis=1)


def _warnings(table: pd.DataFrame, same: dict) -> list[str]:
    found = []
    if blank := int((table["contrast"] < 0.01).sum()):
        found.append(f"{blank} images are blank or nearly so")
    if same["of_them_with_different_classes"]:
        found.append(f"{same['of_them_with_different_classes']} identical images have different classes")
    if same["validation_rows_identical_to_a_training_row"]:
        found.append(
            f"{same['validation_rows_identical_to_a_training_row']} validation images are also in training"
        )
    return found


def measure(ctx: JobContext) -> JobOutput:
    p = ctx.params
    images, labels, split = _images.load(ctx, p.image_size)
    total = len(images)
    parts, holdout = _images.parts(p, labels, split)

    # Nothing below ever sees the holdout.
    train = parts[0][0][~holdout]
    images, labels = images[~holdout], labels[~holdout].reset_index(drop=True)
    y, names = classes.encode(labels, train)
    seen = y >= 0
    images, y, train = images[seen], y[seen], train[seen]
    table = _images.describe(images)
    if p.questions:
        return study._answers(ctx, table, {}, y, names, train, total)

    same = study.repeated(_images.fingerprints(images), y, train)
    guess = _nearest(images[~train], _typical(images, y, train, len(names)))
    truth, pairs = y[~train], pd.Series(list(zip(y[~train], guess, strict=True)))
    wrong = pairs[truth != guess].value_counts().head(8)
    side, channels = images.shape[1], 3 if images.ndim == 4 else 1
    pixels = images[train]
    steady = pixels.reshape(len(pixels), side, side, channels).std(axis=0).max(axis=2) < 2
    example = Params()
    facts = {
        "what_this_is": "labelled images. Each column was measured on every image (shares and positions go "
        "from 0 to 1, from the top left corner; 'drawn' is what differs from the background). The models see "
        "the pixels, not these columns",
        "measured_on": "training and validation images; the holdout was not looked at",
        "rows": total,
        "images": {
            "training": int(train.sum()),
            "validation": int((~train).sum()),
            "size": [side, side],
            "channels": channels,
            "pixel_mean": _round(pixels.mean() / 255),
            "pixel_std": _round(pixels.std() / 255),
            "share_of_pixels_that_never_change": _round(steady.mean()),
            "split_given_with_the_data": split is not None,
        },
        "training_cost": {
            "limit": LIMIT_GMAC,
            "default_network": round(cost(example, side, channels, int(train.sum()), len(names))),
            "note": "it grows with epochs, channels, convolutions, dense, image_size squared, the grid and "
            "validation_periods; an experiment above the limit is refused",
        },
        "time_column": None,
        "columns": _columns(table, list(table.columns), []),
        "other_columns": [],
        "warnings": _warnings(table, same),
        "inputs_that_moved_in_validation_in_deviations": _moved(table, train),
        "nearly_identical_inputs": _twins(table),
        "repeated_images": same,
        "target": study.class_facts(y, names, train),
        "relations_with_the_target": study.relations(table, y, names),
        "classes_hardest_to_tell_apart": study.hard_pairs(table, y, names),
        "comparing_with_the_mean_image_of_each_class": {
            "validation_accuracy": _round((truth == guess).mean()),
            "worst_classes": {
                names[c]: _round(v)
                for c, v in pd.Series(truth == guess).groupby(truth).mean().nsmallest(5).items()
            },
            "common_confusions": [
                {"is": names[a], "taken_for": names[b], "images": int(n)} for (a, b), n in wrong.items()
            ],
        },
    }
    return _save(ctx, facts, total, f"{total} images measured")
