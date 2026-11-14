"""LoRA adapters for the lm-B-116 step vote on top of the merged 107 model (saved_models/qwen35_4b_lifemate).

lm-B-116 (LB 68.52) served base Qwen3.5-4B + the LoRAs of 107, 101 and 096. The image holds 107 merged instead of the base
(the Docker guide keeps base models out of the image), so 107 votes as the plain model and 101 / 096 become delta adapters:
W107 + s * (B_x A_x - B_107 A_107) = W0 + s * B_x A_x, exact up to the fp16 rounding of W107. Rank 2r: A = [A_x; A_107],
B = [B_x, -B_107], same alpha / r. Keys get vLLM's Qwen3.5 names (`model.language_model.layers.*`, as in lm-B-116).

    python make_vote_loras.py --ref <ckpt 107> --ckpt 101=<ckpt-000494 101> --ckpt 096=<ckpt-000494 096> --out <saved_models>
"""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

PREFIX = "base_model.model.model.layers."
SHA = {"107": "58c1a0b23185e102", "101": "320fe2de19fca113", "096": "24e3f325e3a69619"}  # adapter_state.pt (sha256 prefix)


def load(ck: Path, name: str):
    import hashlib

    got = hashlib.sha256((ck / "adapter_state.pt").read_bytes()).hexdigest()[:16]
    if got != SHA[name]:
        raise SystemExit(f"{name}: adapter_state.pt sha {got} != {SHA[name]}")
    state = torch.load(ck / "adapter_state.pt", map_location="cpu")
    cfg = json.loads((ck / "adapter_config.json").read_text())
    bad = [k for k in state if not (k.startswith(PREFIX) and k.endswith((".lora_A.weight", ".lora_B.weight")))]
    if bad or not state or cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("modules_to_save"):
        raise SystemExit(f"{name}: unexpected LoRA {bad[:3]} {cfg}")
    return state, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="name=dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref, rcfg = load(Path(a.ref), "107")
    for item in a.ckpt:
        name, ck = item.split("=", 1)
        state, cfg = load(Path(ck), name)
        if set(state) != set(ref) or (cfg["r"], cfg["lora_alpha"], sorted(cfg["target_modules"])) != (
                rcfg["r"], rcfg["lora_alpha"], sorted(rcfg["target_modules"])):
            raise SystemExit(f"{name}: modules / rank differ from 107")
        out = {}
        for k in state:
            if not k.endswith(".lora_A.weight"):
                continue
            b = k.replace(".lora_A.", ".lora_B.")
            new = "base_model.model.model.language_model.layers." + k[len(PREFIX):]
            out[new] = torch.cat([state[k], ref[k]], 0).to(torch.float32).contiguous()
            out[new.replace(".lora_A.", ".lora_B.")] = torch.cat([state[b], -ref[b]], 1).to(torch.float32).contiguous()
        dst = Path(a.out) / f"lora_{name}_minus_107"
        dst.mkdir(parents=True, exist_ok=True)
        save_file(out, str(dst / "adapter_model.safetensors"))
        conf = dict(cfg, r=2 * cfg["r"], lora_alpha=2 * cfg["lora_alpha"], lora_dropout=0.0, inference_mode=True,
                    base_model_name_or_path="qwen35_4b_lifemate")
        (dst / "adapter_config.json").write_text(json.dumps(conf, indent=1))
        print(name, dst, len(out), "tensors, rank", conf["r"])


if __name__ == "__main__":
    main()
