"""Copy local Gemma 4 answers (scripts/vlm_local/run_gemma.py) into a separate VLM cache dir, so
the pipeline can run offline on the private historic plans with KELPOD_VLM_CACHE pointing there.
Same weights as the API model (gemma-4-31b-it), served locally with vLLM; prompt v1.

    uv run python scripts/vlm_local/to_cache.py ~/kelpod-runs/vlm-reader/local/answers \
        ~/kelpod-runs/vlm-reader/local-cache
"""

import json
import sys
from pathlib import Path

from kelpod.vlm import client
from kelpod.vlm.reading import PROMPT


def main(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    params = {"max_tokens": 6000, "temperature": 0.0}
    n = 0
    for f in sorted(src.glob("*.json")):
        rec = json.loads(f.read_text())
        if rec.get("prompt_sha") != client.sha(PROMPT.encode()):
            print("skip (other prompt):", f.name)
            continue
        h = client.sha(json.dumps([client.DEFAULT_MODEL, rec["prompt_sha"], rec["image_sha"],
                                   params], sort_keys=True).encode())[:32]  # fmt: skip
        out = {**rec, "params": params, "served": "local vLLM (same open weights)"}
        (dst / f"{h}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        n += 1
    print(f"{n} answers -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()))
