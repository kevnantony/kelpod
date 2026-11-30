"""Aggregate runs/exp-e/step0/results/*.jsonl into markdown tables (printed; numbers only)."""
import glob
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "runs/exp-e/step0/results"
rows = [json.loads(line) for f in sorted(glob.glob(str(R / "*.jsonl"))) for line in open(f)]
METHODS = ["raw", "nlm_unsharp", "adaptive_close", "realesrgan_anime6b", "realesrgan_x4plus"]
out = []
errs = [r for r in rows if "error" in r]
out.append(f"rows {len(rows)}, errors {len(errs)}: " + "; ".join(f"{e['id']}/{e['method']}/s{e['seed']}: {e['error'][:80]}" for e in errs[:5]))

real = [r for r in rows if r["split"] == "real" and "error" not in r]
out += ["", "### real plans", "", "| plan | method | seed | rooms | closure | scale err % | room IoU (oracle) | wall F1 (oracle) | support centre | support band | flagged len share | walls |", "|" + "---|" * 12]
for pid in sorted({r["id"] for r in real}):
    for m in METHODS:
        for s in (1, 2):
            for r in sorted([x for x in real if x["id"] == pid and x["method"] == m and x["seed"] == s], key=lambda x: str(x.get("plan"))):
                sc = r.get("score") or {}
                sp = r.get("support") or {}
                name = pid + (f"#plan{r['plan']}" if r.get("plan") is not None else "")
                out.append(f"| {name} | {m} | {s} | {r['n_rooms']}" + (f" (gt {sc['gt_rooms']})" if sc else "") +
                           f" | {r['room_closure']} | {sc.get('scale_err_pct', '-')} | {sc.get('iou', '-')} ({sc.get('iou_oracle', '-')}) | "
                           f"{sc.get('wall_f1', '-')} ({sc.get('wall_f1_oracle', '-')}) | {sp.get('support_center', '-')} | {sp.get('support_band', '-')} | {sp.get('flagged_len_share', '-')} | {r['n_walls']} |")

syn = [r for r in rows if r["split"] == "val-synth" and "error" not in r]
by = defaultdict(dict)
for r in syn:
    by[(r["method"], r["seed"])][r["id"]] = r
keys = ["correct_closed", "closed", "room_iou", "room_recall", "room_precision", "wall_f1", "edit_cost", "total_area_error", "crash"]
out += ["", "### val-synth (synthetic), paired by plan vs raw, same seed", ""]
for s in (1, 2):
    raw = by.get(("raw", s), {})
    out += [f"seed {s}", "", "| method | n paired | " + " | ".join(keys) + " | support centre (mean) | plans support<0.8 |", "|" + "---|" * (len(keys) + 4)]
    for m in METHODS:
        d = by.get((m, s), {})
        ids = sorted(set(d) & set(raw))
        if not ids:
            continue
        cells = []
        for k in keys:
            a = [raw[i]["panel"].get(k) for i in ids]
            b = [d[i]["panel"].get(k) for i in ids]
            p = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
            if not p:
                cells.append("-"); continue
            ma, mb = st.mean(x for x, _ in p), st.mean(y for _, y in p)
            cells.append(f"{mb:.3f}" if m == "raw" else f"{mb:.3f} ({mb - ma:+.3f})")
        sup = [d[i]["support"]["support_center"] for i in ids if d[i].get("support") and d[i]["support"]["support_center"] is not None]
        out.append(f"| {m} | {len(ids)} | " + " | ".join(cells) + f" | {st.mean(sup):.3f} | {sum(1 for x in sup if x < 0.8)} |" if sup else f"| {m} | {len(ids)} | " + " | ".join(cells) + " | - | - |")
    out.append("")
print("\n".join(out))

# paired differences with bootstrap CI (val-synth)
import random

random.seed(0)
print("\n### val-synth paired difference vs raw, bootstrap 95% CI (synthetic; 2000 resamples)\n")
print("| seed | method | n | d correct_closed [CI] better/worse | d edit_cost [CI] better/worse | d room_iou [CI] |\n|---|---|---|---|---|---|")
for s in (1, 2):
    raw = by.get(("raw", s), {})
    for m in METHODS[1:]:
        d = by.get((m, s), {})
        ids = sorted(set(d) & set(raw))
        cells = []
        for k, lower in (("correct_closed", False), ("edit_cost", True), ("room_iou", False)):
            diffs = [d[i]["panel"][k] - raw[i]["panel"][k] for i in ids if d[i]["panel"].get(k) is not None and raw[i]["panel"].get(k) is not None]
            if not diffs:
                cells.append("-"); continue
            bs = sorted(st.mean(random.choices(diffs, k=len(diffs))) for _ in range(2000))
            better = sum(1 for x in diffs if (x < -1e-9 if lower else x > 1e-9))
            worse = sum(1 for x in diffs if (x > 1e-9 if lower else x < -1e-9))
            cells.append(f"{st.mean(diffs):+.3f} [{bs[50]:+.3f}, {bs[1949]:+.3f}]" + ("" if k == "room_iou" else f" {better}/{worse}"))
        print(f"| {s} | {m} | {len(ids)} | " + " | ".join(cells) + " |")
