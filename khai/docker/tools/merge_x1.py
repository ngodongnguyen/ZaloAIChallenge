"""Merge the X1 LoRA (k005 ckpt-000305) into Qwen3.5-4B exactly like lmlib.qwen35smoke.merge_for_vllm, without transformers.

merge_for_vllm loads the text model in float16, peft merges W += (alpha/r) * B @ A (computed in float32 on CPU, then cast to
float16), and every model.language_model.* tensor is written back as float16 over a copy of the original checkpoint
(configs, tokenizer, vision and mtp tensors untouched). Same here, tensor by tensor.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BASE = Path("D:/zac_docker/hf/Qwen3.5-4B")
CKPT = Path("C:/Project/zalo_research/loop/runs_work/k005-x1-mask-noisy/output/lm_q35_full/sft_q35_full/ckpt-000305")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/zac_docker/weights/qwen35")

cfg = json.loads((CKPT / "adapter_config.json").read_text())
scale = cfg["lora_alpha"] / cfg["r"]
assert not cfg.get("use_rslora") and not cfg.get("use_dora") and not cfg.get("fan_in_fan_out")
lora = torch.load(CKPT / "adapter_state.pt", map_location="cpu", weights_only=True)
pairs = {}
for k, v in lora.items():
    stem, ab = k.rsplit(".lora_", 1)
    target = "model.language_model." + stem[len("base_model.model.model."):] + ".weight"
    pairs.setdefault(target, {})[ab.split(".")[0]] = v
assert all(set(p) == {"A", "B"} for p in pairs.values())

OUT.mkdir(parents=True, exist_ok=True)
for f in BASE.iterdir():
    if f.is_file() and not f.name.endswith(".safetensors"):
        shutil.copy(f, OUT / f.name)
used, n_fp16 = set(), 0
for shard in sorted(BASE.glob("*.safetensors")):
    t = load_file(str(shard))
    for k in list(t):
        if not k.startswith("model.language_model."):
            continue
        w = t[k].to(torch.float16)
        if k in pairs:
            a, b = pairs[k]["A"].float(), pairs[k]["B"].float()
            delta = (b @ a) * scale
            assert delta.shape == w.shape, (k, delta.shape, w.shape)
            w = w + delta.to(torch.float16)
            used.add(k)
        t[k] = w.contiguous()
        n_fp16 += 1
    save_file(t, str(OUT / shard.name), metadata={"format": "pt"})
    del t
missing = sorted(set(pairs) - used)
report = {"ckpt": str(CKPT), "scale": scale, "lora_targets": len(pairs), "merged": len(used), "missing": missing[:5],
          "language_model_tensors_fp16": n_fp16}
(OUT / "merge_report.json").write_text(json.dumps(report, indent=1))
print(report)
assert not missing
