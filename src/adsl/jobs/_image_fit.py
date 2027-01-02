"""The training behind image_classification."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pandas as pd

try:
    import torch
except ImportError as exc:
    raise ImportError(
        "image_classification needs PyTorch: pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc
from torch import nn
from torch.nn import functional as F

from adsl.contracts.result import Diagnostics
from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs import _classes as classes
from adsl.jobs import _images
from adsl.jobs.image_classification import GRID_EPOCHS, GRID_IMAGES, Augment, Params, too_expensive

LOOK = 1024  # images at a time when only predicting
KEEP = 0.98  # of the moving average of the weights, per step


class _Block(nn.Module):
    def __init__(self, before: int, after: int, p: Params, halve: bool) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for number in range(p.convolutions):
            source = before if number == 0 else after
            layers.append(nn.Conv2d(source, after, p.kernel, padding=p.kernel // 2, bias=not p.batch_norm))
            layers += [nn.BatchNorm2d(after)] if p.batch_norm else []
            layers.append(nn.ReLU())
        self.body = nn.Sequential(*layers)
        self.short = nn.Conv2d(before, after, 1) if p.residual else None
        self.halve = halve

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        found = self.body(x)
        if self.short is not None:
            found = found + self.short(x)
        return F.max_pool2d(found, 2) if self.halve else found


def network(p: Params, side: int, colours: int, count: int) -> nn.Module:
    layers: list[nn.Module] = []
    width = side * side * colours
    if p.model == "cnn":
        before, size = colours, side
        for after in p.channels:
            layers.append(_Block(before, after, p, halve=size >= 2))
            before, size = after, max(size // 2, 1)
        if p.pool == "average":
            layers.append(nn.AdaptiveAvgPool2d(1))
            size = 1
        width = before * size * size
    layers.append(nn.Flatten())
    for after in p.dense if p.model != "linear" else []:
        layers += [nn.Dropout(p.dropout)] if p.dropout else []
        layers += [nn.Linear(width, after), nn.ReLU()]
        width = after
    return nn.Sequential(*layers, nn.Linear(width, count))


def changed(x: torch.Tensor, a: Augment, dice: torch.Generator) -> torch.Tensor:
    """Each image of a normalized batch, moved and altered at random. Its border fills what enters."""
    n = len(x)

    def between(limit: float) -> torch.Tensor:
        return (torch.rand(n, generator=dice) * 2 - 1) * limit

    if a.shift or a.rotate or a.zoom or a.shear:
        turn, size, slant = between(a.rotate) * math.pi / 180, 1 + between(a.zoom), between(a.shear)
        cos, sin = torch.cos(turn) / size, torch.sin(turn) / size
        rows = [cos, slant * cos - sin, between(2 * a.shift), sin, slant * sin + cos, between(2 * a.shift)]
        grid = F.affine_grid(torch.stack(rows, dim=1).view(n, 2, 3), list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    if a.flip:
        x = torch.where(torch.rand(n, 1, 1, 1, generator=dice) < 0.5, x.flip(3), x)
    if a.brightness:
        x = x + between(2 * a.brightness).view(n, 1, 1, 1)
    if a.erase:
        side = x.shape[2]
        size = max(1, round(a.erase * side))
        top, left = (torch.randint(0, side - size + 1, (n, 1, 1), generator=dice) for _ in range(2))
        place = torch.arange(side)
        down = (place.view(1, -1, 1) >= top) & (place.view(1, -1, 1) < top + size)
        across = (place.view(1, 1, -1) >= left) & (place.view(1, 1, -1) < left + size)
        x = x.masked_fill((down & across).unsqueeze(1), 0.0)
    return x


class _Pixels:
    """Images as normalized tensors, a batch at a time."""

    def __init__(self, images: np.ndarray, train: np.ndarray) -> None:
        self.images = torch.from_numpy(images if images.ndim == 4 else images[..., None])
        some = self.images[torch.from_numpy(np.flatnonzero(train)[:20000])].float() / 255
        self.mean, self.std = some.mean(dim=(0, 1, 2)), some.std(dim=(0, 1, 2)).clamp(min=1e-3)

    def batch(self, rows: torch.Tensor) -> torch.Tensor:
        return ((self.images[rows].float() / 255 - self.mean) / self.std).permute(0, 3, 1, 2)


def train_network(p: Params, seed: int, pixels: _Pixels, y: np.ndarray, rows: np.ndarray, count, epochs: int):
    """Returns the network and its mean loss in each epoch."""
    torch.manual_seed(seed)
    dice = torch.Generator().manual_seed(seed)
    side, colours = pixels.images.shape[1], pixels.images.shape[3]
    model = network(p, side, colours, count).to(memory_format=torch.channels_last)
    truth, rows = torch.from_numpy(y.astype("int64")), torch.from_numpy(rows)
    weight = None
    if p.balanced:
        shares = torch.bincount(truth[rows], minlength=count).clamp(min=1).float()
        weight = len(rows) / (count * shares)
    judge = nn.CrossEntropyLoss(weight=weight, label_smoothing=p.label_smoothing)
    steps = epochs * max(1, math.ceil(len(rows) / p.batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=p.learning_rate, weight_decay=p.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, p.learning_rate, total_steps=steps + 1)
    steady = copy.deepcopy(model) if p.average_weights else None
    altered = p.augment != Augment()
    losses = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for some in rows[torch.randperm(len(rows), generator=dice)].split(p.batch_size):
            if len(some) == 1 and p.batch_norm:
                continue  # its variance would be zero
            x = pixels.batch(some)
            x = changed(x, p.augment, dice) if altered else x
            loss = judge(model(x.contiguous(memory_format=torch.channels_last)), truth[some])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += float(loss.detach()) * len(some)
            if steady is not None:
                with torch.no_grad():
                    kept = zip(steady.state_dict().values(), model.state_dict().values(), strict=True)
                    for old, new in kept:
                        old.lerp_(new, 1 - KEEP) if old.is_floating_point() else old.copy_(new)
        losses.append(total / len(rows))
        if not math.isfinite(losses[-1]):
            raise ValueError("the training diverged: use a smaller learning_rate")
        print(f"epoch {len(losses)} of {epochs}: loss {losses[-1]:.4f}", flush=True)
    return steady or model, losses


@torch.no_grad()
def chances(model: nn.Module, pixels: _Pixels, rows: np.ndarray) -> np.ndarray:
    model.eval()
    found = [torch.softmax(model(pixels.batch(some)), dim=1) for some in torch.from_numpy(rows).split(LOOK)]
    return torch.cat(found).double().numpy()


def _search(p: Params, seed: int, pixels: _Pixels, y: np.ndarray, rows: np.ndarray, count: int):
    options = p.combinations()
    if not options:
        return p, ""
    mixed = np.random.default_rng(seed).permutation(rows)
    fitted, judged = (
        mixed[: int(len(rows) * 0.8)][:GRID_IMAGES],
        mixed[int(len(rows) * 0.8) :][: GRID_IMAGES // 4],
    )
    if len(judged) < classes.MIN_PER_SPLIT:
        return p, "; grid search skipped: too few training images"
    tried = []
    for values in options:
        candidate = Params.model_validate(p.model_dump(exclude={"grid"}) | values)
        try:
            model, _ = train_network(candidate, seed, pixels, y, fitted, count, GRID_EPOCHS)
            loss = classes.scores(y[judged], chances(model, pixels, judged))["log_loss"]
        except ValueError:  # it diverged
            loss = math.inf
        tried.append((loss, len(tried), candidate, values))
    tried.sort(key=lambda t: t[:2])
    best, worst = tried[0], tried[-1]
    return best[2], (
        f"; grid search of {len(tried)} with {len(fitted)} images and {GRID_EPOCHS} epochs: best "
        f"{json.dumps(best[3])} log loss {best[0]:.4g}, worst {json.dumps(worst[3])} log loss {worst[0]:.4g}"
    )


def _clean(p: Params, images: np.ndarray, y: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, str]:
    use, said = train.copy(), []
    places = np.flatnonzero(train)
    if p.drop_blank:
        flat = images[places].reshape(len(places), -1)
        blank = places[flat.std(axis=1) < 2.5]
        use[blank] = False
        said.append(f"{len(blank)} blank")
    if p.drop_duplicates or p.drop_conflicts:
        rows = pd.DataFrame({"same": _images.fingerprints(images[places]), "y": y[places]}, index=places)
        if p.drop_conflicts:
            bad = rows.index[rows.groupby("same")["y"].transform("nunique") > 1]
            use[bad] = False
            said.append(f"{len(bad)} identical with different classes")
        if p.drop_duplicates:
            bad = rows.index[rows.duplicated()]
            said.append(f"{int(use[bad].sum())} repeated")
            use[bad] = False
    if use.sum() < classes.MIN_PER_SPLIT:
        raise ValueError(f"the cleaning leaves {int(use.sum())} training images")
    return use, ", ".join(said)


def fit(ctx: JobContext) -> JobOutput:
    p: Params = ctx.params
    # Threads split the sums and change their rounding, and a training amplifies it. An experiment runs beside
    # others and its confirmation alone, with more threads: with one always, both give the same network.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    images, labels, split = _images.load(ctx, p.image_size)
    parts, holdout = _images.parts(p, labels, split)
    y, names = classes.encode(labels, ~holdout)
    warnings = []
    if unseen := int((y[holdout] < 0).sum()):
        warnings.append(f"{unseen} holdout images have a class that was never seen; they are left out")
    holdout &= y >= 0
    side, colours, count = images.shape[1], 3 if images.ndim == 4 else 1, len(names)
    if problem := too_expensive(p, side, colours, int(parts[0][0].sum()), count):
        raise ValueError(problem)

    found, main = [], None
    for train, valid in parts:
        use, cleaned = _clean(p, images, y, train)
        pixels, rows = _Pixels(images, use), np.flatnonzero(use)
        chosen, searched = _search(p, ctx.seed, pixels, y, rows, count)
        model, losses = train_network(chosen, ctx.seed, pixels, y, rows, count, p.epochs)
        guess = chances(model, pixels, np.flatnonzero(valid))
        scored = classes.scores(y[valid], guess)
        naive = classes.usual(y[use], int(valid.sum()), count)
        scored |= {f"baseline_{k}": v for k, v in classes.scores(y[valid], naive).items()}
        found.append(scored)
        main = main or (model, pixels, rows, valid, guess, cleaned, searched, losses)
    model, pixels, rows, valid, guess, cleaned, searched, losses = main
    metrics = {k: float(np.mean([one[k] for one in found])) for k in found[0]}
    some = np.sort(np.random.default_rng(ctx.seed).permutation(rows)[:10000])
    metrics |= {f"train_{k}": v for k, v in classes.scores(y[some], chances(model, pixels, some)).items()}
    if ctx.score_holdout:
        scored = classes.scores(y[holdout], chances(model, pixels, np.flatnonzero(holdout)))
        metrics |= {f"holdout_{k}": v for k, v in scored.items()}
        naive = classes.usual(y[use], int(holdout.sum()), count)
        metrics |= {f"holdout_baseline_{k}": v for k, v in classes.scores(y[holdout], naive).items()}

    errors = classes.where_it_fails(y[valid], guess, names, _images.describe(images[valid]))
    errors["accuracy_by_validation_part"] = [round(one["accuracy"], 4) for one in found]
    errors["training_loss_by_epoch"] = [round(v, 4) for v in losses]
    files = {
        "metrics.json": json.dumps(metrics, indent=2),
        "errors.json": json.dumps(errors, indent=1),
        "diagnostics.json": Diagnostics(importance=[], warnings=warnings).model_dump_json(indent=2),
    }
    for name, text in files.items():
        (ctx.work_dir / name).write_text(text, encoding="utf-8")
    table = {"image": np.flatnonzero(valid), "actual": y[valid], "predicted": guess.argmax(axis=1)}
    pd.DataFrame(table | {"chance": guess.max(axis=1)}).to_csv(
        ctx.work_dir / "class_predictions.csv", index=False
    )
    torch.save(model.state_dict(), ctx.work_dir / "network.pt")
    size = sum(v.numel() for v in model.parameters())
    return JobOutput(
        metrics=metrics,
        artifacts=[*files, "class_predictions.csv", "network.pt"],
        summary=(
            f"{p.model} of {size} weights, {count} classes, {side}x{side}x{colours}, on {len(rows)} train / "
            f"{int(valid.sum())} validation / {int(holdout.sum())} holdout images"
            + (f"; training images cleaned: {cleaned}" if cleaned else "")
            + searched
            + (f"; mean of {len(found)} validation parts" if len(found) > 1 else "")
            + f"; training loss {losses[0]:.4g} in the first epoch, {losses[-1]:.4g} in the last"
            + f"; error analysis: {classes.summary_of_errors(errors)}"
            + "".join(f"; warning: {w}" for w in warnings)
        ),
    )
