"""Classification of small images with neural networks trained from zero on the CPU.

The split comes with the data or is random, with the shares of the classes kept; it is the same for every
experiment. A network is described by its parameters and can never bring code or weights of its own. The cost
of the training is computed beforehand and limited, so that an experiment fits its time and can be repeated.
"""

from __future__ import annotations

from itertools import product
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from adsl.contracts.base import Strict
from adsl.execution.job_types import JobContext, JobOutput, JobType
from adsl.jobs.image_profile import JOB as IMAGE_PROFILE
from adsl.jobs.tabular_classification import specs

MAX_GRID = 6
TUNABLE = ("learning_rate", "weight_decay", "dropout", "label_smoothing", "batch_size")
GRID_IMAGES = 8000  # to fit each combination, and a quarter as many to judge it
GRID_EPOCHS = 3
LIMIT_GMAC = 2500  # billions of multiplications of one training: some 6 minutes with a single thread


class Augment(Strict):
    """Random changes of each training image, new in every epoch."""

    shift: float = Field(default=0, ge=0, le=0.3, description="share of the side")
    rotate: float = Field(default=0, ge=0, le=45, description="degrees")
    zoom: float = Field(default=0, ge=0, le=0.4)
    shear: float = Field(default=0, ge=0, le=0.4, description="slants the image")
    flip: bool = Field(default=False, description="mirror; only if a mirrored image keeps its class")
    erase: float = Field(default=0, ge=0, le=0.5, description="side of a random square that is erased")
    brightness: float = Field(default=0, ge=0, le=0.5)


class Params(Strict):
    validation_fraction: float = Field(default=0.15, ge=0.05, le=0.4)
    holdout_fraction: float = Field(
        default=0.15, ge=0.05, le=0.4, description="not used if the data brings its own holdout"
    )
    validation_periods: int = Field(
        default=1,
        ge=1,
        le=3,
        description="trains and validates on so many different parts; the metrics are their mean",
    )
    image_size: int | None = Field(
        default=None, ge=8, le=128, description="side in pixels; null: as they come, 64 at most"
    )
    drop_duplicates: bool = Field(default=False, description="cleaning: identical training images count once")
    drop_conflicts: bool = Field(
        default=False, description="cleaning: drops identical training images with different classes"
    )
    drop_blank: bool = Field(default=False, description="cleaning: drops training images without contrast")
    model: Literal["cnn", "mlp", "linear"] = Field(
        default="cnn", description="convolutional, dense layers only, or a linear model on the pixels"
    )
    channels: list[Annotated[int, Field(ge=4, le=128)]] = Field(
        default=[16, 32], min_length=1, max_length=4, description="cnn: one block each, that halves the side"
    )
    convolutions: int = Field(default=1, ge=1, le=3, description="cnn: per block")
    kernel: Literal[3, 5] = 3
    batch_norm: bool = True
    residual: bool = Field(default=False, description="cnn: adds the input of each block to its output")
    pool: Literal["flatten", "average"] = Field(
        default="flatten", description="cnn: what reaches the dense layers"
    )
    dense: list[Annotated[int, Field(ge=8, le=1024)]] = Field(
        default=[64], max_length=3, description="hidden dense layers of cnn and mlp"
    )
    dropout: float = Field(default=0.0, ge=0, le=0.7, description="before each dense layer")
    epochs: int = Field(default=5, ge=1, le=60)
    batch_size: int = Field(default=128, ge=16, le=1024)
    learning_rate: float = Field(default=0.003, gt=0, le=0.1, description="highest of a one-cycle schedule")
    weight_decay: float = Field(default=0.0001, ge=0, le=0.5)
    label_smoothing: float = Field(default=0.0, ge=0, le=0.3)
    balanced: bool = Field(default=False, description="weighs every class the same, for rare classes")
    augment: Augment = Field(default_factory=Augment)
    average_weights: bool = Field(
        default=False, description="uses a moving average of the weights, steadier than the last ones"
    )
    grid: dict[str, Annotated[list[Any], Field(min_length=1, max_length=4)]] = Field(
        default_factory=dict,
        description=f"grid search of at most {MAX_GRID} combinations over {list(TUNABLE)}: short trainings "
        "inside the training data, never on validation",
    )

    @model_validator(mode="after")
    def _coherent(self):
        if wrong := sorted(set(self.grid) - set(TUNABLE)):
            raise ValueError(f"grid: cannot tune {wrong}; it can tune {list(TUNABLE)}")
        found = self.combinations()
        if len(found) > MAX_GRID:
            raise ValueError(f"grid: {len(found)} combinations, at most {MAX_GRID}")
        for values in found:
            type(self).model_validate(self.model_dump(exclude={"grid"}) | values)
        return self

    def combinations(self) -> list[dict[str, Any]]:
        if not self.grid:
            return []
        return [dict(zip(self.grid, values, strict=True)) for values in product(*self.grid.values())]


def operations(p: Params, side: int, colours: int, classes: int) -> int:
    """Multiplications to look at one image once."""
    total, width = 0, side * side * colours
    if p.model == "cnn":
        before, size = colours, side
        for after in p.channels:
            for number in range(p.convolutions):
                total += (before if number == 0 else after) * after * p.kernel**2 * size * size
            if p.residual:
                total += before * after * size * size
            before, size = after, max(size // 2, 1)
        width = before * (size * size if p.pool == "flatten" else 1)
    for after in [*(p.dense if p.model != "linear" else []), classes]:
        total += width * after
        width = after
    return total


def cost(p: Params, side: int, colours: int, images: int, classes: int) -> float:
    """Billions of multiplications to train: about three passes per image and epoch."""
    seen = images * p.epochs * p.validation_periods
    seen += len(p.combinations()) * min(images, GRID_IMAGES) * GRID_EPOCHS * p.validation_periods
    return 3 * operations(p, side, colours, classes) * seen / 1e9


def too_expensive(p: Params, side: int, colours: int, images: int, classes: int) -> str | None:
    found = cost(p, side, colours, images, classes)
    if found <= LIMIT_GMAC:
        return None
    return (
        f"the training costs {found:.0f} and the limit is {LIMIT_GMAC}: use fewer epochs, channels or "
        "convolutions, a smaller image_size or fewer validation_periods"
    )


def check(params: Params, columns: list[str], facts: dict | None = None) -> list[str]:
    problems = []
    if len(params.combinations()) < 2:
        problems.append(f"give a grid of 2 to {MAX_GRID} combinations over {list(TUNABLE)}")
    if facts and "images" in facts:
        seen = facts["images"]
        side = params.image_size or seen["size"][0]
        classes = facts["target"]["classes"]
        problems.append(too_expensive(params, side, seen["channels"], seen["training"], classes))
    return [text for text in problems if text]


def stricter(parameters: dict[str, Any]) -> dict[str, Any]:
    return parameters | {"validation_periods": max(2, parameters.get("validation_periods", 1))}


def run(ctx: JobContext) -> JobOutput:
    from adsl.jobs._image_fit import fit  # PyTorch loads only in the job's own process

    return fit(ctx)


QUESTION = ("validation_fraction", "holdout_fraction", "validation_periods")
JOB = JobType(
    name="image_classification",
    description="Tell the class of small images with a neural network trained from zero, with augmentation.",
    params_model=Params,
    metrics=specs(),
    run=run,
    requires_data=True,
    frozen_params=QUESTION,
    question_params=QUESTION,
    explorer=IMAGE_PROFILE,
    check=check,
    stricter=stricter,
)
JOB_TYPES = [JOB]
