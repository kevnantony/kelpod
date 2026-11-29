import sys, json, time, hashlib, io, base64, pathlib
sys.path.insert(0, "/home/kevin.antony/kelpod-wt/vlm-reader/src")
import numpy as np, PIL.Image, torch
from kelpod.vlm.reading import PROMPT, page_png
from vllm import LLM, SamplingParams
D = pathlib.Path.home() / "kelpod-data/real/user-feedback-2026-11-24"
OUT = pathlib.Path.home() / "kelpod-runs/vlm-reader/local/answers"; OUT.mkdir(exist_ok=True, parents=True)
MODEL = str(pathlib.Path.home() / "kelpod-models/gemma-4-31b-it")
def main():
    gpu = torch.cuda.get_device_name(0) + f" x{torch.cuda.device_count()}"
    t0 = time.time()
    llm = LLM(MODEL, tensor_parallel_size=torch.cuda.device_count(), dtype=__import__("os").environ.get("DTYPE","bfloat16"), max_model_len=int(__import__("os").environ.get("MAXLEN","16384")), enforce_eager=bool(__import__("os").environ.get("EAGER")),
              limit_mm_per_prompt={"image": 1}, gpu_memory_utilization=0.92, quantization=__import__("os").environ.get("QUANT") or None)
    print("load s", time.time() - t0, flush=True)
    sp = SamplingParams(temperature=0, max_tokens=6000)
    for stem in ["bauernhaeuser-oberbayern-1900-tafel71", "villa-garten-vorhof", "villa-gundel-drempelgeschoss"]:
        img = np.array(PIL.Image.open(D / f"{stem}.jpg").convert("L"))
        for variant in ["native", "up2"]:
            png = page_png(img, variant)
            uri = "data:image/png;base64," + base64.b64encode(png).decode()
            msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                                 {"type": "text", "text": PROMPT}]}]
            t = time.time()
            o = llm.chat(msgs, sp)[0].outputs[0]
            rec = dict(model="google/gemma-4-31B-it (local vLLM, "+__import__("os").environ.get("DTYPE","bfloat16")+(" "+__import__("os").environ.get("QUANT","") if __import__("os").environ.get("QUANT") else "")+")", variant=variant,
                       prompt_sha=hashlib.sha256(PROMPT.encode()).hexdigest(),
                       image_sha=hashlib.sha256(png).hexdigest(), text=o.text,
                       seconds=time.time() - t, gpu=gpu, finish_reason=o.finish_reason)
            (OUT / f"{stem}__{variant}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1))
            print(stem, variant, rec["seconds"], o.finish_reason, len(o.token_ids), flush=True)
    print("total s", time.time() - t0)


if __name__ == '__main__':
    main()
