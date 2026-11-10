"""Soup of Kiet-format LoRA checkpoints (lmlib.sft: adapter_state.pt + adapter_config.json + COMPLETE) as one exact LoRA.

The mean of the deltas s * B_i @ A_i (same s = alpha / r for every input) equals s * B @ A with A = [A_1; ...; A_n]
stacked on the rank axis and B = [B_1, ..., B_n] / n, so the soup is a rank n*r adapter with alpha n*alpha (same s).
lmlib.qwen35smoke.merge_for_vllm then merges it like any checkpoint.

  python loop/kiet_soup.py --ckpts A/ckpt-000610 B/ckpt-000305 --out kiet/soup_l1_c1/ckpt-000915
"""
import argparse
import json
import shutil
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="new folder named ckpt-<number>")
    a = ap.parse_args()
    cks = [Path(c) for c in a.ckpts]
    cfgs = [json.loads((c / "adapter_config.json").read_text()) for c in cks]
    for c in cfgs:
        assert not c.get("use_rslora") and not c.get("rank_pattern") and not c.get("alpha_pattern"), c
        assert c["lora_alpha"] / c["r"] == cfgs[0]["lora_alpha"] / cfgs[0]["r"], "different scales"
        assert sorted(c["target_modules"]) == sorted(cfgs[0]["target_modules"]), "different target modules"
    states = [torch.load(c / "adapter_state.pt", map_location="cpu") for c in cks]
    keys = sorted(states[0])
    assert all(sorted(s) == keys for s in states), "different adapter keys"
    n, out = len(states), {}
    for k in keys:
        if ".lora_A." in k:
            out[k] = torch.cat([s[k].float() for s in states], dim=0)
        elif ".lora_B." in k:
            out[k] = torch.cat([s[k].float() for s in states], dim=1) / n
        else:
            raise ValueError(f"unexpected key {k}")
    # exactness check on one module: mean of the deltas == B @ A of the soup
    ka = next(k for k in keys if ".lora_A." in k)
    kb = ka.replace(".lora_A.", ".lora_B.")
    want = sum(s[kb].float() @ s[ka].float() for s in states) / n
    err = (out[kb] @ out[ka] - want).abs().max().item()
    assert err < 1e-4 * max(want.abs().max().item(), 1e-6), err
    dest = Path(a.out)
    tmp = dest.with_name(dest.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    dtype = states[0][ka].dtype
    torch.save({k: v.to(dtype) for k, v in out.items()}, tmp / "adapter_state.pt")
    cfg = dict(cfgs[0], r=cfgs[0]["r"] * n, lora_alpha=cfgs[0]["lora_alpha"] * n)
    (tmp / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (tmp / "SOUP.txt").write_text("mean of the deltas of:\n" + "\n".join(str(c) for c in cks) + "\n", encoding="utf-8")
    (tmp / "COMPLETE").write_text("soup")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    print("soup", [str(c) for c in cks], "->", dest, f"rank {cfg['r']} alpha {cfg['lora_alpha']} max err {err:.2e}")


if __name__ == "__main__":
    main()
