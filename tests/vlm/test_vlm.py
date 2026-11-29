"""Experiment D (VLM reader): parsing, constraint helpers, cache/offline behaviour. No network."""

from __future__ import annotations

import json

import numpy as np
import pytest

from kelpod.contracts import DimensionLabel, OcrAnnotations, RoomStamp
from kelpod.vlm import client
from kelpod.vlm.apply import VlmHints, prepare
from kelpod.vlm.reading import extract_json, page_png, parse_answer, read_plan, tiles

ANSWER = """```json
{
 "plans": [{"label": "EG", "bbox": [100, 100, 900, 900], "kind": "floor_plan"}],
 "main_plan": 0,
 "unit": "cm",
 "overall_width_m": "10,50",
 "overall_depth_m": 14.7,  // from the right chain
 "scale_ratio": null,
 "scale_bar_m": null,
 "rooms": [
  {"name": "Wohnen", "area_m2": "20,91", "center": [300, 400], "exterior": false},
  {"name": "Terrasse", "area_m2": 4.92, "center": [950, 500], "exterior": false},
 ],
 "dimensions": [{"value_m": 1.785, "text": "178⁵", "orient": "h", "side": "top", "row": 0}],
 "n_rooms": 1
}
```"""


def test_parse_answer_tolerates_fences_comments_commas_and_german_numbers():
    r = parse_answer(ANSWER)
    assert r.ok
    assert r.overall_width_m == pytest.approx(10.5)
    assert r.overall_depth_m == pytest.approx(14.7)
    assert [x.name for x in r.interior_rooms()] == ["Wohnen"]
    assert r.rooms[0].area_m2 == pytest.approx(20.91)
    assert r.rooms[1].exterior  # "Terrasse" is exterior even if the model said false
    assert r.dimensions[0].value_m == pytest.approx(1.785)
    assert r.main_bbox() == (100, 100, 900, 900)


def test_parse_answer_garbage():
    r = parse_answer("I cannot read this plan.")
    assert not r.ok and r.error


def test_extract_json_braces_in_strings():
    assert extract_json('x {"a": "}{", "b": [1, 2,]} y') == {"a": "}{", "b": [1, 2]}


def test_page_png_variants():
    from io import BytesIO

    from PIL import Image

    img = np.full((300, 400), 255, np.uint8)
    assert Image.open(BytesIO(page_png(img, "native"))).size == (400, 300)
    assert Image.open(BytesIO(page_png(img, "up2"))).size == (800, 600)
    assert len(tiles(img)) == 4


def _ocr():
    return OcrAnnotations(
        dimensions=[
            DimensionLabel(value_m=v, text=str(v), anchor=(10.0, 10.0))
            for v in (1.785, 28.65, 4.27)
        ],
        room_stamps=[RoomStamp(name="Wohnen", area_m2=2091.0, text="Wohnen", anchor=(30.0, 40.0))],
    )


def test_prepare_filters_dims_and_fixes_stamp_areas():
    r = parse_answer(ANSWER)
    r.dimensions = r.dimensions * 4 + [
        type(r.dimensions[0])(v, "", "h", "top", 0) for v in (4.27, 2.0, 3.0, 5.0)
    ]
    hints = VlmHints(r, 100, 100)
    _, ocr = prepare(hints, None, _ocr())
    assert sorted(d.value_m for d in ocr.dimensions) == [1.785, 4.27]  # 28.65 is a misread
    assert ocr.room_stamps[0].area_m2 == pytest.approx(20.91)
    assert hints.exterior_anchors == [(95.0, 50.0)]


def test_offline_cache_miss_gives_no_reading(tmp_path, monkeypatch):
    monkeypatch.setenv("KELPOD_VLM_CACHE", str(tmp_path))
    monkeypatch.setenv("KELPOD_VLM_OFFLINE", "1")
    r = read_plan(np.full((50, 50), 255, np.uint8), variant="native")
    assert not r.ok and "offline" in r.error


def test_cache_hit_costs_no_request(tmp_path, monkeypatch):
    monkeypatch.setenv("KELPOD_VLM_CACHE", str(tmp_path))
    monkeypatch.delenv("KISSKI_API_KEY", raising=False)
    png = page_png(np.full((50, 50), 255, np.uint8), "native")
    key = client._cache_key(client.DEFAULT_MODEL, "p", png, {"max_tokens": 6000,
                                                             "temperature": 0.0})  # fmt: skip
    (tmp_path / f"{key}.json").write_text(json.dumps({"text": "{}"}))
    ans = client.ask("p", png)
    assert ans.cached and ans.text == "{}"


def test_budget_cap_blocks_before_sending(tmp_path, monkeypatch):
    monkeypatch.setenv("KELPOD_VLM_CACHE", str(tmp_path))
    monkeypatch.setenv("KISSKI_API_KEY", "dummy")
    monkeypatch.setenv("KELPOD_VLM_DAILY_MAX", "0")
    with pytest.raises(client.BudgetExhausted):
        client.ask("p", b"png")
