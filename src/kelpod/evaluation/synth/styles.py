"""Drawing styles of the synthetic generator, split into **train** and **held-out** (test-only).

``docs/EVAL_PROTOCOL.md`` §2: the test-synth-v2 and fresh splits use the held-out style **v2**
(``"heldout"``) whose fonts, hatch spacings, line weights and scan-damage profiles are never sampled
for training. Every option carries a ``pool``: ``train``, ``heldout`` (v2, current) or
``heldout_v1`` (retired 2026-11-30: its solid/poché and cross-hatched walls are what real historic
plans use, so training may now use them). :func:`sample_style` only ever draws from the pool of the
requested style, and ``generate(..., style="train")`` (the default) is byte-identical to the
generator before the styles existed (the train pools hold exactly the old fixed choices).
``style="heldout_v1"`` reproduces the retired test-synth (v1) bit for bit, for audits.

Adding a new *train* option is allowed (it changes training data, not the frozen splits). Moving an
option from ``heldout`` to train is not: it leaks the test style into training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np

StyleSplit = Literal["train", "heldout", "heldout_v1"]
STYLE_SPLITS: tuple[str, ...] = ("train", "heldout", "heldout_v1")


@dataclass(frozen=True)
class FontOption:
    name: str
    spec: str | None
    """``None`` = the generator default (:func:`kelpod.evaluation.synth.text.font_path`, DejaVu Sans
    with a Hershey-simplex fallback); a font file path; or ``hershey:<cv2 font face>``."""
    pool: str

    @property
    def heldout(self) -> bool:
        """In the current held-out style (v2). The retired v1 options are not held out any more."""
        return self.pool == "heldout"


@dataclass(frozen=True)
class HatchOption:
    name: str
    pattern: Literal["diag45", "diag135", "cross", "solid"]
    spacing_mm: float
    pool: str

    @property
    def heldout(self) -> bool:
        """In the current held-out style (v2). The retired v1 options are not held out any more."""
        return self.pool == "heldout"


@dataclass(frozen=True)
class LineWeightOption:
    name: str
    scale: float
    """Multiplies every line width (walls, hatching, thin lines, ticks)."""
    pool: str

    @property
    def heldout(self) -> bool:
        """In the current held-out style (v2). The retired v1 options are not held out any more."""
        return self.pool == "heldout"


@dataclass(frozen=True)
class DamageOption:
    name: str
    pool: str

    @property
    def heldout(self) -> bool:
        """In the current held-out style (v2). The retired v1 options are not held out any more."""
        return self.pool == "heldout"


_URW = "/usr/share/fonts/opentype/urw-base35"

FONTS: dict[str, FontOption] = {
    o.name: o
    for o in (
        FontOption("default", None, pool="train"),
        FontOption("urw_gothic", f"{_URW}/URWGothic-Book.otf", pool="heldout_v1"),
        FontOption("nimbus_sans_narrow", f"{_URW}/NimbusSansNarrow-Regular.otf", pool="heldout_v1"),
        FontOption("nimbus_mono", f"{_URW}/NimbusMonoPS-Regular.otf", pool="heldout_v1"),
        FontOption("hershey_duplex", "hershey:2", pool="heldout_v1"),  # cv2.FONT_HERSHEY_DUPLEX
        FontOption("hershey_complex", "hershey:3", pool="heldout_v1"),  # cv2.FONT_HERSHEY_COMPLEX
        # held-out v2 (2026-11-30): faces no training pool contains (style_v1 never uses Hershey
        # triplex / complex-small, nor the Droid fallback face)
        FontOption("hershey_triplex", "hershey:4", pool="heldout"),
        FontOption("hershey_complex_small", "hershey:5", pool="heldout"),
        FontOption(
            "droid_fallback",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            pool="heldout",
        ),
    )
}
HATCHES: dict[str, HatchOption] = {
    o.name: o
    for o in (
        HatchOption("diag45", "diag45", 1.6, pool="train"),
        HatchOption("diag135_dense", "diag135", 1.0, pool="heldout_v1"),
        HatchOption("cross", "cross", 2.0, pool="heldout_v1"),
        HatchOption("solid", "solid", 0.0, pool="heldout_v1"),
        # held-out v2: widely spaced hatching (training spacings stay in 1.3 to 3.0 mm; rotation by
        # 90 degrees cannot turn a 45 into a different spacing)
        HatchOption("diag45_wide", "diag45", 3.8, pool="heldout"),
        HatchOption("diag135_wide", "diag135", 3.8, pool="heldout"),
    )
}
LINE_WEIGHTS: dict[str, LineWeightOption] = {
    o.name: o
    for o in (
        LineWeightOption("standard", 1.0, pool="train"),
        LineWeightOption("heavy", 1.6, pool="heldout_v1"),
        LineWeightOption("fine", 0.7, pool="heldout_v1"),
        # held-out v2: far outside the training range 0.85 to 1.35
        LineWeightOption("hairline", 0.5, pool="heldout"),
        LineWeightOption("extra_heavy", 2.0, pool="heldout"),
    )
}
DAMAGES: dict[str, DamageOption] = {
    o.name: o
    for o in (
        DamageOption("scan", pool="train"),
        DamageOption("diazo", pool="heldout_v1"),  # Lichtpause: tinted, mottled paper, pale lines
        DamageOption("photocopy", pool="heldout_v1"),  # hard contrast, speckle, toner streaks, edge
        DamageOption("faded", pool="heldout_v1"),  # patchy fading and broken lines
        # held-out v2
        DamageOption("aged", pool="heldout"),  # yellowed paper, foxing spots, browned edges
        DamageOption("waterdamage", pool="heldout"),  # tide-line rings, ink run, cockled paper
    )
}
AXES = {"font": FONTS, "hatch": HATCHES, "line_weight": LINE_WEIGHTS, "damage": DAMAGES}


def pool(axis: str, split: StyleSplit) -> list[str]:
    """Option names of one axis that belong to ``split`` (sorted, so sampling is stable)."""
    if split not in STYLE_SPLITS:
        raise ValueError(f"style must be one of {STYLE_SPLITS}, not {split!r}")
    return sorted(name for name, o in AXES[axis].items() if o.pool == split)


def heldout_font_files() -> set[str]:
    """Font files of the current held-out style (v2) and of the retired v1 (both stay out of the
    generator's default font)."""
    return {o.spec for o in FONTS.values() if o.pool != "train" and o.spec and ":" not in o.spec}


@dataclass(frozen=True)
class StyleChoice:
    """The options one plan was drawn with."""

    split: StyleSplit
    font: str
    hatch: str
    line_weight: str
    damage: str

    @property
    def is_heldout_any(self) -> bool:
        return any(AXES[a][getattr(self, a)].pool != "train" for a in AXES)

    def to_dict(self) -> dict:
        return asdict(self)


TRAIN_DEFAULT = StyleChoice("train", "default", "diag45", "standard", "scan")


def sample_style(split: StyleSplit, rng: np.random.Generator | None = None) -> StyleChoice:
    """Draw one option per axis from the pool of ``split``.

    For ``train`` an axis with a single option consumes no random numbers, so the default
    generator output does not depend on ``rng`` while the train pools hold one option each.
    """
    picks = {}
    for axis in AXES:
        names = pool(axis, split)
        if len(names) == 1:
            picks[axis] = names[0]
        else:
            if rng is None:
                raise ValueError("an rng is needed to sample a style with several options")
            picks[axis] = str(rng.choice(names))
    choice = StyleChoice(split, **picks)
    if split == "train" and choice.is_heldout_any:  # defensive; pool() already excludes them
        raise AssertionError(f"train style sampled a held-out option: {choice}")
    return choice
