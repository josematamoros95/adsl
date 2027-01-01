"""Reading labelled images, and describing each one with a few numbers.

Two formats, in one or more files. `.npz`: arrays `images` (n, height, width[, 3]), `labels` (n) and, if the
split is fixed, `split` (n) with 0 training, 1 validation, 2 holdout. `.zip`: one folder per class with the
image files, optionally inside train/, validation/ and test/.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from adsl.execution.job_types import JobContext
from adsl.jobs import _classes as classes

SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
SPLITS = {"train": 0, "training": 0, "val": 1, "valid": 1, "validation": 1, "test": 2, "holdout": 2}
MAX_IMAGES = 200_000
MAX_SIDE = 64  # of an image when the parameters do not say; larger ones are reduced
MAX_BYTES = 1_200_000_000


def _resize(image: np.ndarray, side: int) -> np.ndarray:
    from PIL import Image

    if image.shape[:2] == (side, side):
        return image
    return np.asarray(Image.fromarray(image).resize((side, side), Image.Resampling.BILINEAR))


def _from_npz(path: Path, side: int | None):
    with np.load(path, allow_pickle=False) as data:
        if not {"images", "labels"} <= set(data.files):
            raise ValueError(f"{path.name} needs the arrays images and labels; it has {data.files}")
        images, labels = data["images"], data["labels"]
        split = data["split"].astype(int) if "split" in data.files else None
    if images.ndim == 4 and images.shape[3] == 1:
        images = images[..., 0]
    if images.ndim not in (3, 4) or (images.ndim == 4 and images.shape[3] != 3):
        raise ValueError(f"images must be (n, height, width) or (n, height, width, 3), not {images.shape}")
    if len(images) != len(labels) or (split is not None and len(split) != len(labels)):
        raise ValueError("images, labels and split must have the same length")
    if len(images) > MAX_IMAGES:
        raise ValueError(f"{len(images)} images; at most {MAX_IMAGES} fit")
    if images.dtype != np.uint8:
        low, high = float(images.min()), float(images.max())
        if low < 0 or high > 255 or not np.isfinite(high):
            raise ValueError("pixels must be between 0 and 255, or between 0 and 1")
        images = (images * (255 if high <= 1 else 1)).round().astype(np.uint8)
    side = side or min(max(images.shape[1:3]), MAX_SIDE)
    if images.shape[1:3] != (side, side):
        images = np.stack([_resize(image, side) for image in images])
    return images, labels, split


def _from_zip(path: Path, side: int | None):
    from PIL import Image

    side, images, labels, split = side or MAX_SIDE, [], [], []
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if PurePosixPath(n).suffix.lower() in SUFFIXES]
        names = [n for n in names if len(PurePosixPath(n).parts) > 1 and "__MACOSX" not in n]
        if not names or len(names) > MAX_IMAGES:
            raise ValueError(f"{path.name} has {len(names)} images in class folders; 1 to {MAX_IMAGES} fit")
        for name in sorted(names):
            folders = PurePosixPath(name).parts[:-1]
            with Image.open(io.BytesIO(archive.read(name))) as image:
                kind = "L" if image.mode in ("1", "L", "I;16", "I") else "RGB"
                images.append(np.asarray(image.convert(kind).resize((side, side), Image.Resampling.BILINEAR)))
            labels.append(folders[-1])
            split.append(next((SPLITS[f.lower()] for f in folders[:-1] if f.lower() in SPLITS), -1))
    if len({i.ndim for i in images}) > 1:  # some gray, some in colour
        images = [np.repeat(i[..., None], 3, axis=2) if i.ndim == 2 else i for i in images]
    found = np.array(split)
    if (found < 0).all():
        found = None
    elif (found < 0).any():
        raise ValueError(f"{path.name}: some images are outside train/, validation/ and test/")
    return np.stack(images), np.array(labels), found


def load(ctx: JobContext, side: int | None) -> tuple[np.ndarray, pd.Series, np.ndarray | None]:
    """Images as (n, side, side[, 3]) bytes, their labels, and the split if the data fixes it."""
    if not ctx.datasets:
        raise ValueError("no dataset given")
    readers = {".npz": _from_npz, ".zip": _from_zip}
    found = []
    for path in ctx.datasets:
        if path.suffix.lower() not in readers:
            raise ValueError(f"{path.name}: images come in .npz or .zip files")
        found.append(readers[path.suffix.lower()](path, side))
    images, labels, split = zip(*found, strict=True)
    if len({i.shape[1:] for i in images}) > 1 or len({s is None for s in split}) > 1:
        raise ValueError("the files differ in size, colour or in having a split; set image_size")
    images = np.concatenate(images)
    if images.nbytes > MAX_BYTES:
        raise ValueError(f"the images take {images.nbytes / 1e6:.0f} MB; reduce image_size")
    return images, pd.Series(np.concatenate(labels)), None if split[0] is None else np.concatenate(split)


def parts(p, labels: pd.Series, split: np.ndarray | None):
    """(training, validation) masks, the main one first, and the holdout. A split in the data is respected."""
    codes = pd.factorize(labels)[0]
    if split is None or not (split == 2).any():
        valid, holdout = classes.random_parts(codes, None, p)
    else:
        valid, holdout = classes.random_parts(codes, split == 2, p)
    if split is not None and (split == 1).any():
        valid = [split == 1, *valid[1:]]
    found = [(~v & ~holdout, v) for v in valid]
    sizes = [int(m.sum()) for m in (*found[0], holdout)] if found else [0]
    if min(sizes) < classes.MIN_PER_SPLIT:
        raise ValueError(f"too few images per split {sizes}; each needs {classes.MIN_PER_SPLIT}")
    return found, holdout


def fingerprints(images: np.ndarray) -> np.ndarray:
    """A number per image, equal for identical ones."""
    return pd.factorize(np.array([hash(image.tobytes()) for image in images]))[0]


def describe(images: np.ndarray, block: int = 5000) -> pd.DataFrame:
    """What can be said of an image without knowing what it shows. The background is its usual border."""
    found = []
    for start in range(0, len(images), block):
        part = images[start : start + block].astype("float32") / 255
        colour = part if part.ndim == 4 else None
        gray = part.mean(axis=3) if colour is not None else part
        n, side = len(gray), gray.shape[1]
        border = np.concatenate([gray[:, 0], gray[:, -1], gray[:, :, 0], gray[:, :, -1]], axis=1)
        back = np.median(border, axis=1)
        drawn = np.abs(gray - back[:, None, None])
        mass = drawn.sum(axis=(1, 2)) + 1e-6
        place = (np.arange(side) + 0.5) / side
        rows, cols = drawn.sum(axis=2) / mass[:, None], drawn.sum(axis=1) / mass[:, None]
        row, col = rows @ place, cols @ place
        above, beside = place[None] - row[:, None], place[None] - col[:, None]
        high, wide = (rows * above**2).sum(axis=1), (cols * beside**2).sum(axis=1)
        crossed = np.einsum("nij,ni,nj->n", drawn, above, beside) / mass
        on = drawn > 0.25
        used_rows, used_cols = on.any(axis=2), on.any(axis=1)
        third = side // 3
        half = side // 2
        one = {
            "brightness": gray.mean(axis=(1, 2)),
            "contrast": gray.std(axis=(1, 2)),
            "background": back,
            "drawn_share": on.mean(axis=(1, 2)),
            "center_row": row,
            "center_col": col,
            "spread_rows": np.sqrt(high),
            "spread_cols": np.sqrt(wide),
            "slant": crossed / (high + 1e-6),
            "box_height": used_rows.sum(axis=1) / side,
            "box_width": used_cols.sum(axis=1) / side,
            "edges": np.abs(np.diff(gray, axis=1)).mean(axis=(1, 2))
            + np.abs(np.diff(gray)).mean(axis=(1, 2)),
            "left_right_symmetry": 1 - np.abs(drawn - drawn[:, :, ::-1]).sum(axis=(1, 2)) / (2 * mass),
            "top_bottom_symmetry": 1 - np.abs(drawn - drawn[:, ::-1]).sum(axis=(1, 2)) / (2 * mass),
            "border_drawn": np.abs(border - back[:, None]).mean(axis=1),
            "center_drawn": drawn[:, third : side - third, third : side - third].mean(axis=(1, 2)),
            "top_share": drawn[:, :half].sum(axis=(1, 2)) / mass,
            "strokes_across_middle_row": (np.diff(on[:, half].astype(int), axis=1) == 1).sum(axis=1)
            + on[:, half, 0],
            "strokes_down_middle_col": (np.diff(on[:, :, half].astype(int), axis=1) == 1).sum(axis=1)
            + on[:, 0, half],
        }
        if colour is not None:
            one |= {name: colour[..., i].mean(axis=(1, 2)) for i, name in enumerate(("red", "green", "blue"))}
            one["colourfulness"] = colour.std(axis=3).mean(axis=(1, 2))
        assert all(len(v) == n for v in one.values())
        found.append(pd.DataFrame(one))
    return pd.concat(found, ignore_index=True).astype("float64")
