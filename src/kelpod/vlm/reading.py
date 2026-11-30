"""The VLM *reads* the plan (semantics), the CV pipeline stays the geometer (experiment D).

``read_plan(page)`` sends the cleaned page image with one prompt and parses the answer into a
:class:`VlmReading`: the plans on the sheet, the overall building size, the room stamps
(name, stamped area, rough position), exterior spaces, the dimension values, the scale.
Positions are normalised to 0..1000 of the image and treated as rough hints only.
"""

from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

PROMPT_VERSION = "v1"

PROMPT = """You are reading a scanned architectural floor plan (German conventions, DIN 1356-1).
Read it like an architect and return ONE JSON object, nothing else (no markdown fences).

Coordinates: normalised to the image, x from 0 (left) to 1000 (right), y from 0 (top) to 1000
(bottom). Positions only need to be roughly right.

Units: German plans write metres with a comma ("4,27" = 4.27 m) or centimetres as integers
("427" = 4.27 m); a small raised digit after a number is millimetres ("178 with raised 5" =
178.5 cm = 1.785 m; "5,50 with raised 5" = 5.505 m). Convert every length to metres.

Return exactly these keys:
{
 "plans": [{"label": str, "bbox": [x0, y0, x1, y1], "kind": "floor_plan" | "section" |
            "elevation" | "site" | "detail" | "legend"}],
 "main_plan": int,              // index into plans of the largest floor plan
 "unit": "m" | "cm" | "mm" | "unknown",   // how the dimension numbers are written
 "overall_width_m": number | null,  // total outer width of the building in the main plan, from
                                    // the outermost horizontal dimension (sum of a chain if needed)
 "overall_depth_m": number | null,  // total outer depth, from the outermost vertical dimension
 "scale_ratio": number | null,  // e.g. 100 for "M 1:100" if written on the sheet
 "scale_bar_m": number | null,  // length of a drawn scale bar in metres, if there is one
 "rooms": [{"name": str, "area_m2": number | null, "center": [x, y], "exterior": bool}],
     // every room stamp / room name inside the main plan; area as stamped ("20,91 m²" = 20.91).
     // exterior = true for spaces outside the heated building: Terrasse, Balkon, Loggia,
     // Garten, Hof, Vorhof, Altan, Veranda, Freisitz, Vorgarten, Laube.
 "dimensions": [{"value_m": number, "text": str, "orient": "h" | "v",
                 "side": "top" | "bottom" | "left" | "right" | "inside",
                 "row": int}],   // every dimension number; row 0 = the chain closest to the
                                 // building on that side, larger = further out
 "n_rooms": int                 // number of enclosed interior rooms (corridors, baths count)
}
If something is not on the plan, use null or an empty list. Do not invent values."""

EXTERIOR_WORDS = (
    "terrasse", "balkon", "loggia", "garten", "hof", "altan", "veranda", "freisitz",
    "laube", "vorplatz", "freitreppe",
)  # fmt: skip


@dataclass
class VlmRoom:
    name: str
    area_m2: float | None
    center: tuple[float, float] | None  # 0..1000 normalised
    exterior: bool


@dataclass
class VlmDim:
    value_m: float
    text: str
    orient: str
    side: str
    row: int


@dataclass
class VlmReading:
    plans: list[dict] = field(default_factory=list)
    main_plan: int = 0
    unit: str = "unknown"
    overall_width_m: float | None = None
    overall_depth_m: float | None = None
    scale_ratio: float | None = None
    scale_bar_m: float | None = None
    rooms: list[VlmRoom] = field(default_factory=list)
    dimensions: list[VlmDim] = field(default_factory=list)
    n_rooms: int | None = None
    raw: str = ""
    ok: bool = False
    error: str | None = None
    seconds: float = 0.0
    cached: bool = False
    variant: str = "native"

    def main_bbox(self) -> tuple[float, float, float, float] | None:
        if 0 <= self.main_plan < len(self.plans):
            b = self.plans[self.main_plan].get("bbox")
            if isinstance(b, list) and len(b) == 4 and all(_num(v) is not None for v in b):
                x0, y0, x1, y1 = (float(v) for v in b)
                if x1 > x0 and y1 > y0:
                    return (x0, y0, x1, y1)
        return None

    def interior_rooms(self) -> list[VlmRoom]:
        return [r for r in self.rooms if not r.exterior]


def _num(v) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, str):
        s = v.strip().replace("m²", "").replace("m2", "").replace("m", "").strip()
        s = s.replace(",", ".")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def extract_json(text: str) -> dict:
    """The first top-level JSON object in the answer (tolerates fences and // comments)."""
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object in the answer")
    depth, end, in_str, esc = 0, None, False, False
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    body = t[start:end] if end else t[start:]
    body = re.sub(r"(?m)//[^\n\"]*$", "", body)
    body = re.sub(r",\s*([}\]])", r"\1", body)
    return json.loads(body)


def parse_answer(text: str) -> VlmReading:
    r = VlmReading(raw=text)
    try:
        d = extract_json(text)
    except Exception as exc:  # noqa: BLE001
        r.error = f"unparseable answer: {exc}"
        return r
    r.plans = [p for p in d.get("plans") or [] if isinstance(p, dict)]
    mp = _num(d.get("main_plan"))
    r.main_plan = int(mp) if mp is not None else 0
    r.unit = str(d.get("unit") or "unknown")
    r.overall_width_m = _pos(d.get("overall_width_m"))
    r.overall_depth_m = _pos(d.get("overall_depth_m"))
    r.scale_ratio = _pos(d.get("scale_ratio"))
    r.scale_bar_m = _pos(d.get("scale_bar_m"))
    for rm in d.get("rooms") or []:
        if not isinstance(rm, dict) or not str(rm.get("name") or "").strip():
            continue
        name = str(rm["name"]).strip()
        c = rm.get("center")
        center = None
        if isinstance(c, list) and len(c) == 2 and all(_num(v) is not None for v in c):
            center = (float(_num(c[0])), float(_num(c[1])))
        ext = bool(rm.get("exterior")) or any(w in name.lower() for w in EXTERIOR_WORDS)
        r.rooms.append(VlmRoom(name, _pos(rm.get("area_m2")), center, ext))
    for dm in d.get("dimensions") or []:
        if not isinstance(dm, dict):
            continue
        v = _pos(dm.get("value_m"))
        if v is None or v > 200:
            continue
        row = _num(dm.get("row"))
        r.dimensions.append(
            VlmDim(v, str(dm.get("text") or ""), str(dm.get("orient") or "?"),
                   str(dm.get("side") or "?"), int(row) if row is not None else 0)
        )  # fmt: skip
    nr = _num(d.get("n_rooms"))
    r.n_rooms = int(nr) if nr is not None else None
    r.ok = True
    return r


def _pos(v) -> float | None:
    x = _num(v)
    return x if x is not None and x > 0 else None


# ------------------------------------------------------------------------------------------------
# images
# ------------------------------------------------------------------------------------------------

MAX_SIDE_PX = 2400  # keep requests small; the API resizes anyway


def page_png(image: np.ndarray, variant: str = "native") -> bytes:
    """PNG bytes of the page image. ``native``: as is (downscaled only above MAX_SIDE_PX);
    ``up2``: 2x Lanczos upscale (for low-resolution scans), same cap."""
    from PIL import Image

    arr = image
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    w, h = im.size
    f = 2.0 if variant == "up2" else 1.0
    f = min(f, MAX_SIDE_PX / max(w, h)) if max(w, h) * f > MAX_SIDE_PX else f
    if abs(f - 1.0) > 1e-3:
        im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def vlm_image(source, page_index: int = 0, dpi: float = 200.0) -> np.ndarray:
    """The image the VLM sees: raster inputs at their native resolution (the clean step
    resamples them), PDFs rendered at ``dpi`` like the pipeline; 8-bit grayscale. Same page
    frame as the cleaned page up to the clean step's small deskew, so 0..1000 positions map."""
    from pathlib import Path

    from PIL import Image

    p = Path(source)
    if p.suffix.lower() == ".pdf":
        from kelpod.clean.io import load

        return load(p, dpi=dpi)[page_index]
    im = Image.open(p)
    if page_index:
        im.seek(page_index)
    return np.array(im.convert("L"))


def pick_variant(image: np.ndarray) -> str:
    """2x upscale for small scans (longest side under 1000 px), native otherwise."""
    return "up2" if max(image.shape[:2]) < 1000 else "native"


PROMPT_V2 = PROMPT.replace(
    """ "rooms": [{"name": str, "area_m2": number | null, "center": [x, y], "exterior": bool}],""",
    """ "rooms": [{"name": str, "area_m2": number | null, "center": [x, y], "exterior": bool}],
     // a room is a space with a room stamp or room name (Wohnen, Küche, Bad, Flur, Zimmer,
     // Kammer, Stube, Diele, Treppe ...). NOT rooms: slab or beam labels (Massivplatte,
     // Unterzug, Sturz), position numbers, material notes, legends, dimension texts.""",
).replace(
    """ "n_rooms": int""",
    """ "chains": [{"orient": "h" | "v", "side": "top" | "bottom" | "left" | "right" | "inside",
             "row": int, "values_m": [number, ...], "total_m": number | null}],
     // the same dimensions grouped into chains, left-to-right or top-to-bottom; total_m =
     // the overall dimension that spans this chain if one is drawn
 "n_rooms": int""",
)

TILE_PROMPT = """This image is one tile (part) of a scanned architectural floor plan (German
conventions, DIN 1356-1). Read only what is fully visible in this tile and return ONE JSON object,
nothing else. Coordinates are normalised to THIS TILE: x 0 (left) to 1000 (right), y 0 (top) to
1000 (bottom).
Units: "4,27" = 4.27 m; integers on dimension lines are centimetres ("427" = 4.27 m); a small
raised digit is millimetres ("178 with raised 5" = 1.785 m). Convert lengths to metres.
{
 "rooms": [{"name": str, "area_m2": number | null, "center": [x, y], "exterior": bool}],
     // room stamps / names only (exterior = Terrasse, Balkon, Garten, Hof, Vorhof, Altan ...)
 "dimensions": [{"value_m": number, "text": str, "orient": "h" | "v",
                 "center": [x, y]}]    // every dimension number in the tile
}"""

PROMPTS = {"v1": PROMPT, "v2": PROMPT_V2}


def read_plan(
    image: np.ndarray,
    *,
    variant: str | None = None,
    model: str | None = None,
    prompt: str | None = None,
) -> VlmReading:
    """Ask the VLM; never raises (errors end up in ``reading.error``).

    ``variant``: ``native``, ``up2`` or ``tiles`` (full image + 2x2 tiles merged); default from
    ``KELPOD_VLM_VARIANT``, else 2x for small scans. ``prompt``: ``v1``/``v2`` (default from
    ``KELPOD_VLM_PROMPT``, else v1)."""
    import os

    from . import client

    v = variant or os.environ.get("KELPOD_VLM_VARIANT") or pick_variant(image)
    pv = prompt or os.environ.get("KELPOD_VLM_PROMPT") or "v1"
    base_v = pick_variant(image) if v == "tiles" else v
    try:
        ans = client.ask(PROMPTS[pv], page_png(image, base_v), model=model or client.DEFAULT_MODEL)
    except (client.BudgetExhausted, client.VlmUnavailable) as exc:
        return VlmReading(error=f"{type(exc).__name__}: {exc}", variant=v)
    r = parse_answer(ans.text)
    r.seconds, r.cached, r.variant = ans.seconds, ans.cached, v
    if v == "tiles" and r.ok:
        _merge_tiles(r, image, model or client.DEFAULT_MODEL)
    return r


def tiles(image: np.ndarray, n: int = 2, overlap: float = 0.15):
    """(x0, y0, x1, y1) pixel boxes of an n x n grid with overlap."""
    h, w = image.shape[:2]
    out = []
    for j in range(n):
        for i in range(n):
            x0 = max(0, int(w * (i / n - overlap / 2)))
            x1 = min(w, int(w * ((i + 1) / n + overlap / 2)))
            y0 = max(0, int(h * (j / n - overlap / 2)))
            y1 = min(h, int(h * ((j + 1) / n + overlap / 2)))
            out.append((x0, y0, x1, y1))
    return out


def _merge_tiles(r: VlmReading, image: np.ndarray, model: str) -> None:
    """Rooms and dimension values from 2x2 tiles (each sent at 2x) replace the full-image ones
    when the tiles read more; positions are mapped back to the whole image."""
    from concurrent.futures import ThreadPoolExecutor

    from . import client

    h, w = image.shape[:2]
    boxes = tiles(image)

    def one(b):
        x0, y0, x1, y1 = b
        crop = image[y0:y1, x0:x1]
        return b, client.ask(TILE_PROMPT, page_png(crop, "up2"), model=model)

    rooms: list[VlmRoom] = []
    dims: list[VlmDim] = []
    secs = 0.0
    try:
        with ThreadPoolExecutor(4) as ex:
            results = list(ex.map(one, boxes))
    except (client.BudgetExhausted, client.VlmUnavailable) as exc:
        r.error = f"tiles failed: {exc}"
        return
    for (x0, y0, x1, y1), ans in results:
        secs = max(secs, ans.seconds)
        try:
            d = extract_json(ans.text)
        except Exception:  # noqa: BLE001
            continue

        def gmap(c, x0=x0, y0=y0, x1=x1, y1=y1):
            return ((x0 + c[0] / 1000 * (x1 - x0)) / w * 1000,
                    (y0 + c[1] / 1000 * (y1 - y0)) / h * 1000)  # fmt: skip

        for rm in d.get("rooms") or []:
            if not isinstance(rm, dict) or not str(rm.get("name") or "").strip():
                continue
            c = rm.get("center")
            if not (isinstance(c, list) and len(c) == 2 and all(_num(v) is not None for v in c)):
                continue
            gc = gmap((_num(c[0]), _num(c[1])))
            name = str(rm["name"]).strip()
            area = _pos(rm.get("area_m2"))
            dup = next(
                (q for q in rooms if q.name.lower() == name.lower()
                 and q.center and abs(q.center[0] - gc[0]) < 60 and abs(q.center[1] - gc[1]) < 60),
                None,
            )  # fmt: skip
            if dup is not None:
                dup.area_m2 = dup.area_m2 or area
                continue
            ext = bool(rm.get("exterior")) or any(x in name.lower() for x in EXTERIOR_WORDS)
            rooms.append(VlmRoom(name, area, gc, ext))
        for dm in d.get("dimensions") or []:
            if not isinstance(dm, dict):
                continue
            v = _pos(dm.get("value_m"))
            if v is None or v > 200:
                continue
            dims.append(VlmDim(v, str(dm.get("text") or ""), str(dm.get("orient") or "?"),
                               "tile", 0))  # fmt: skip
    r.seconds += secs
    if len(rooms) > len(r.rooms):
        r.rooms = rooms
    r.dimensions = r.dimensions + dims  # union: used as a value set only
