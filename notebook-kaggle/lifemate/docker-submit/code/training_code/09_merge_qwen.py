"""Merge the lm-sft-107 LoRA (SFT 096 + DPO, ckpt-000083) into Qwen/Qwen3.5-4B, same steps as
lmlib.qwen35smoke.merge_for_vllm on Kaggle (CPU, fp16, written over a copy of the original checkpoint), then drop the
vision tower and MTP head: vLLM runs with language_model_only, so the dropped tensors are never used (as lm-A-053).

    python merge_qwen.py --base <Qwen3.5-4B snapshot> --ckpt <ckpt-000083> --out <dir>
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

DROP = ("model.visual.", "mtp.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, ck, out = Path(a.base), Path(a.ckpt), Path(a.out)
    m = AutoModelForCausalLM.from_pretrained(str(src), dtype=torch.float16)
    m = get_peft_model(m, LoraConfig.from_pretrained(str(ck)))
    set_peft_model_state_dict(m, torch.load(ck / "adapter_state.pt", map_location="cpu"))
    m = m.merge_and_unload()
    merged = {"model.language_model." + k[len("model."):]: v for k, v in m.state_dict().items() if k.startswith("model.")}
    del m
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy(f, out / f.name)
    used, changed, dropped, kept, weight_map = set(), 0, 0, 0, {}
    for shard in sorted(src.glob("*.safetensors")):
        t = load_file(str(shard))
        keep = {}
        for k, v in t.items():
            if k.startswith(DROP):
                dropped += v.numel()
                continue
            if k in merged:
                new = merged[k].to(torch.float16).contiguous()
                changed += int(not torch.equal(new, v.to(torch.float16)))
                v = new
                used.add(k)
            keep[k] = v
            kept += v.numel()
            weight_map[k] = shard.name
        save_file(keep, str(out / shard.name), metadata={"format": "pt"})
        del t, keep
    total = sum((out / n).stat().st_size for n in set(weight_map.values()))
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    missing = sorted(set(merged) - used)
    rep = {"ckpt": str(ck), "replaced": len(used), "changed": changed, "n_missing": len(missing), "missing_head": missing[:5],
           "params_kept": kept, "params_dropped": dropped}
    (out / "merge_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))
    if missing or not changed:
        raise SystemExit("merge failed")


if __name__ == "__main__":
    main()
