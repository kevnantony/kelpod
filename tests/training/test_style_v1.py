"""learned-v1 training-style sampler: it must never produce an option that the generator flags as
held out for test-synth-v2 / fresh (``kelpod.evaluation.synth.styles``, docs/EVAL_PROTOCOL.md §2).
The retired v1 held-out options (solid / cross hatching, ...) are no longer forbidden."""

from __future__ import annotations

import dataclasses
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from kelpod.evaluation.synth import styles as S

TRAINING = Path(__file__).resolve().parents[2] / "training"
sys.path.insert(0, str(TRAINING))

from kelpod_train import style_v1 as V  # noqa: E402


def _heldout():
    return {
        "font_specs": {o.spec for o in S.FONTS.values() if o.heldout and o.spec},
        "hatch_names": {n for n, o in S.HATCHES.items() if o.heldout},
        "hatch_lines": [(o.pattern, o.spacing_mm) for o in S.HATCHES.values() if o.heldout],
        "line_scales": [o.scale for o in S.LINE_WEIGHTS.values() if o.heldout],
        "damages": {n for n, o in S.DAMAGES.items() if o.heldout},
    }


def test_generator_still_flags_heldout_options():
    h = _heldout()
    assert h["font_specs"] and h["hatch_names"] and h["hatch_lines"] and h["line_scales"] and h["damages"]


def test_sampler_never_produces_heldout_options():
    h = _heldout()
    hershey_heldout = {int(s.split(":")[1]) for s in h["font_specs"] if s.startswith("hershey:")}
    rng = np.random.default_rng(12345)
    seen = {"font": set(), "hatch": set(), "damage": set(), "aug": set()}
    for _ in range(20000):
        st = V.sample_train_style(rng)
        spec = V.TRAIN_FONTS[st.font]
        assert spec not in h["font_specs"]
        if spec and spec.startswith("hershey:"):
            assert int(spec.split(":")[1]) & 15 not in hershey_heldout
        if spec and not spec.startswith("hershey:"):
            name = Path(spec).name.lower()
            for fam in ("gothic", "nimbussans", "mono"):
                assert fam not in name.replace("-", "")
        assert st.hatch not in h["hatch_names"]
        assert st.hatch_spacing_mm <= 3.0 + 1e-9  # held-out v2 hatch spacing is 3.8 mm
        assert all(abs(st.hatch_spacing_mm - sp) >= 0.5 for _, sp in h["hatch_lines"])
        for s in (st.line_scale, st.wall_line_scale, st.thin_line_scale, st.hatch_line_scale):
            assert 0.85 - 1e-9 <= s <= 1.35 + 1e-9
            assert all(abs(s - x) >= 0.12 for x in h["line_scales"])
        assert st.damage not in h["damages"]
        assert not set(st.augraphy) & set(V.AUGRAPHY_FORBIDDEN)
        seen["font"].add(st.font)
        seen["hatch"].add(st.hatch)
        seen["damage"].add(st.damage)
        seen["aug"].update(st.augraphy)
    # the randomisation is real: every train option is drawn
    assert seen["font"] == set(V.TRAIN_FONTS)
    assert seen["hatch"] == set(V.HATCH_KINDS)
    assert seen["damage"] == set(V.DAMAGE_KINDS)
    assert seen["aug"] == set(V.AUGRAPHY_ALLOWED)


@pytest.mark.parametrize(
    "change",
    [
        {"font": "urw_gothic"},
        {"hatch": "diag45_wide"},
        {"hatch": "diag45", "hatch_spacing_mm": 3.8},
        {"hatch": "diag45", "hatch_spacing_mm": 3.4},
        {"line_scale": 2.0},
        {"wall_line_scale": 0.5},
        {"damage": "aged"},
        {"damage": "waterdamage"},
        {"augraphy": ("Stains",)},
        {"augraphy": ("BadPhotoCopy",)},
    ],
)
def test_guard_rejects_heldout(change):
    base = V.sample_train_style(np.random.default_rng(0))
    V.check_not_heldout(base)
    with pytest.raises(V.HeldOutStyleError):
        V.check_not_heldout(dataclasses.replace(base, **change))


def test_guard_rejects_heldout_font_specs():
    for name, spec in (("x", "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
                       ("y", "hershey:4"), ("z", "hershey:5")):
        V.TRAIN_FONTS[name] = spec
        try:
            with pytest.raises(V.HeldOutStyleError):
                V.check_not_heldout(
                    dataclasses.replace(V.sample_train_style(np.random.default_rng(1)), font=name)
                )
        finally:
            del V.TRAIN_FONTS[name]


def test_training_renderer_never_asks_for_the_heldout_style():
    """The v1 renderer and degrader do not call the generator's held-out style machinery."""
    for f in ("render_v1.py", "degrade_v1.py", "build.py"):
        src = (TRAINING / "kelpod_train" / f).read_text()
        assert "apply_damage" not in src
        assert not re.search(r"""style\s*=\s*["']heldout["']""", src)
        assert "sample_style(" not in src


def test_retired_v1_styles_are_no_longer_forbidden_to_the_guard():
    """Solid and cross hatching (v1 held-out, retired 2026-11-30) pass the guard; the v2 ones do
    not. The sampler does not draw them yet, that is the training side's choice."""
    base = V.sample_train_style(np.random.default_rng(0))
    for hatch in ("solid", "cross", "diag135"):
        V.check_not_heldout(dataclasses.replace(base, hatch=hatch, hatch_spacing_mm=2.0))
    with pytest.raises(V.HeldOutStyleError):
        V.check_not_heldout(dataclasses.replace(base, hatch="diag135", hatch_spacing_mm=3.8))
    for name in ("diag45_wide", "diag135_wide"):
        with pytest.raises(V.HeldOutStyleError):
            V.check_not_heldout(dataclasses.replace(base, hatch=name))


def test_guard_forbids_exact_test_files_by_manifest(tmp_path):
    """Exact test files stay forbidden through the manifests (the style rules above are extra)."""
    import json

    from kelpod.evaluation.splits import check_training_overlap

    sha = "ab" * 32
    test_m = {"test-synth-v2": {"split": "test-synth-v2", "family": "test-synth-v2",
                                "items": [{"id": "s400000", "files": {"plan.pdf": sha}}]}}
    t = tmp_path / "t.json"
    t.write_text(json.dumps({"files": [{"path": "a.png", "sha256": sha}]}))
    assert check_training_overlap([t], test_m)
