"""What the classification jobs share: scores, splits, and where a classifier fails."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss

from adsl.jobs._tabular_features import level_names

METRICS = (
    ("accuracy", "maximize"),
    ("balanced_accuracy", "maximize"),
    ("macro_f1", "maximize"),
    ("log_loss", "minimize"),
)
MAX_CLASSES = 200
MIN_PER_SPLIT = 30


def scores(y: np.ndarray, chances: np.ndarray) -> dict[str, float]:
    """`chances`: one column per class; the classes are the numbers 0, 1, 2..."""
    guess, classes = chances.argmax(axis=1), np.arange(chances.shape[1])
    present = np.unique(y)
    clipped = np.clip(chances, 1e-7, 1)
    return {
        "accuracy": float(accuracy_score(y, guess)),
        "balanced_accuracy": float(np.mean([(guess[y == c] == c).mean() for c in present])),
        "macro_f1": float(f1_score(y, guess, labels=present, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, clipped / clipped.sum(axis=1, keepdims=True), labels=classes)),
    }


def usual(y: np.ndarray, rows: int, classes: int) -> np.ndarray:
    """The naive baseline: always the shares of the classes in training."""
    share = np.bincount(y, minlength=classes) / len(y)
    return np.tile(share, (rows, 1))


def encode(labels: pd.Series, train: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Class numbers, most frequent in training first, and how each one is called outside the data."""
    levels = labels[train].value_counts().index
    if not 2 <= len(levels) <= MAX_CLASSES:
        raise ValueError(f"the target has {len(levels)} classes in training; between 2 and {MAX_CLASSES} fit")
    names = level_names(labels[train])
    return pd.Index(levels).get_indexer(labels), [names[v] for v in levels]


def random_parts(
    labels: np.ndarray, holdout: np.ndarray | None, p, groups: np.ndarray | None = None
) -> tuple[list[np.ndarray], np.ndarray]:
    """Validation parts and the holdout, as masks, for rows without an order.

    Each class keeps its share in every part. The seed is fixed: every experiment is judged on the same rows.
    With `groups`, the rows of one group (a patient, a machine) always fall in the same part.
    """
    rng = np.random.default_rng(20240607)
    place = np.empty(len(labels))
    if groups is None:
        for label in np.unique(labels):
            rows = np.flatnonzero(labels == label)
            place[rows] = (rng.permutation(len(rows)) + 0.5) / len(rows)
    else:
        known, codes = np.unique(groups, return_inverse=True)
        place = ((rng.permutation(len(known)) + 0.5) / len(known))[codes]
    size = p.validation_fraction
    if holdout is None:
        holdout, start = place >= 1 - p.holdout_fraction, 1 - p.holdout_fraction
    else:
        start = 1.0
    parts = []
    for number in range(p.validation_periods):
        top = start - number * size
        if top - size < 0:
            break
        parts.append((place >= top - size) & (place < top) & ~holdout)
    return parts, holdout


def where_it_fails(
    y: np.ndarray, chances: np.ndarray, names: list[str], table: pd.DataFrame | None = None
) -> dict:
    """Facts about the errors on validation data for the next proposals. Texts of the data are never named."""
    guess = chances.argmax(axis=1)
    wrong, sure = guess != y, chances.max(axis=1)
    recall = {names[c]: round(float((guess[y == c] == c).mean()), 3) for c in np.unique(y)}
    pairs = pd.Series(list(zip(y[wrong], guess[wrong], strict=True))).value_counts().head(10)
    found = {
        "wrong": round(float(wrong.mean()), 4),
        "worst_classes_recall": dict(sorted(recall.items(), key=lambda item: item[1])[:12]),
        "most_common_confusions": [
            {"is": names[a], "taken_for": names[b], "share_of_errors": round(n / wrong.sum(), 3)}
            for (a, b), n in pairs.items()
        ],
        "mean_confidence": {
            "when_right": round(float(sure[~wrong].mean()), 3) if (~wrong).any() else None,
            "when_wrong": round(float(sure[wrong].mean()), 3) if wrong.any() else None,
        },
    }
    if table is not None and wrong.any():
        found["share_wrong_by"] = _by_groups(table.reset_index(drop=True), wrong)
    return found


def _by_groups(table: pd.DataFrame, wrong: np.ndarray) -> dict:
    """The columns whose groups, or quarters if they have many values, differ most in errors."""
    found = []
    for name in table.columns:
        column = table[name]
        if column.nunique() < 2:
            continue
        if pd.api.types.is_numeric_dtype(column) and column.nunique() > 12:
            cut = pd.qcut(column, 4, duplicates="drop")
            ranges = np.array([f"{i.left:.4g} to {i.right:.4g}" for i in cut.cat.categories] + ["missing"])
            labels = pd.Series(ranges[cut.cat.codes])  # the code of a gap is -1: the last one
        elif column.nunique() <= 30:
            labels = column.map(level_names(column)).astype("object").where(column.notna(), "missing")
        else:
            continue
        share = pd.Series(wrong).groupby(labels.to_numpy()).agg(["mean", "size"])
        share = share[share["size"] >= 20]["mean"]
        if len(share) > 1:
            found.append((float(share.max() - share.min()), name, share))
    found.sort(key=lambda item: -item[0])
    return {
        name: {str(k): round(float(v), 4) for k, v in share.nlargest(8).items()}
        for _, name, share in found[:6]
    }


def summary_of_errors(found: dict) -> str:
    worst = list(found["worst_classes_recall"].items())[:3]
    text = "worst classes by recall " + ", ".join(f"{k} {v:.3g}" for k, v in worst)
    if found["most_common_confusions"]:
        listed = [
            f"{c['is']} taken for {c['taken_for']} ({c['share_of_errors']:.0%} of the errors)"
            for c in found["most_common_confusions"][:3]
        ]
        text += "; most common confusions: " + ", ".join(listed)
    return text
