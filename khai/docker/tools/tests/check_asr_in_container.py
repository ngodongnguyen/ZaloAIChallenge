"""Inside the image, CPU only: real ASR on N public samples vs the caches behind LB 62.51 (Whisper k103b, Gipformer k101, fused).
LLM is a stand-in, so this checks the environment (transformers / sherpa-onnx versions), paths and the output format."""
import json
import os
import sys
import time

os.environ.setdefault("LM_DEVICE", "cpu")
os.environ.setdefault("LM_MOCK_LLM", "1")
sys.path.insert(0, "/code/lifemate")
from pipeline import Pipeline  # noqa: E402


def load(p):
    return {json.loads(l)["id"]: json.loads(l)["text"] for l in open(p, encoding="utf-8").read().splitlines()[1:]}


W, G, F = load("/ref/whisper.jsonl"), load("/ref/gip.jsonl"), load("/ref/fused.jsonl")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
p = Pipeline("/data")
rows = [r for r in p.rows() if r.get("history")][:N // 2] + [r for r in p.rows() if not r.get("history")][:N - N // 2]
seen = {}
orig_w, orig_g = p._whisper, p._gipformer


def spy_w(items, variant):
    out = orig_w(items, variant)
    if variant == "beam5_prompt":
        seen.setdefault("w", {}).update(out)
    return out


def spy_g(audios):
    out = orig_g(audios)
    seen.setdefault("g", {}).update(out)
    return out


p._whisper, p._gipformer = spy_w, spy_g
stats = {"w": [0, 0], "g": [0, 0], "f": [0, 0]}
for r in rows:
    t0 = time.time()
    texts = p.transcribe(r)
    for a, x in texts.items():
        for key, got, ref in (("w", seen["w"][a], W[a]), ("g", seen["g"][a], G[a]), ("f", x, F[a])):
            stats[key][0] += got == ref
            stats[key][1] += 1
            if got != ref:
                print(f"  diff {key} {a}\n    ref: {ref}\n    got: {got}")
    out = p.run(r)
    print(r["id"], f"{time.time() - t0:.0f}s", json.dumps({k: out[k] for k in ("id", "tool_calls", "state_hash", "time")})[:160])
print({k: f"{a}/{b} identical" for k, (a, b) in stats.items()})
