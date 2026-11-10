"""lm-sft-038 smoke: can the lm-sft-021 LoRA recipe train Qwen/Qwen3.5-4B on a Kaggle T4, merge it and serve it with vLLM?

    python -m lmlib.qwen35smoke probe --config cfg.json   # load, base losses, LoRA fwd+bwd on long examples -> report
    python -m lmlib.qwen35smoke train --config cfg.json   # lmlib.sft.train (the real loop) + peak VRAM -> report
    python -m lmlib.qwen35smoke merge --config cfg.json   # CPU: LoRA merged, written into a copy of the original checkpoint
    python -m lmlib.qwen35smoke vllm  --config cfg.json   # (vLLM venv) load the merged checkpoint, generate dev steps

Switches in cfg: block_kernels hides fla / causal_conv1d, so transformers binds its torch gated-delta path (the
Triton kernels of fla are not proven on sm75); allow_math_sdp keeps the SDPA math kernel that lmlib.sft turns off.
Every command writes cfg["report_path"] even when it fails, so the notebook can compare paths instead of dying.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path


def block_kernels() -> None:
    for m in ("fla", "causal_conv1d"):
        sys.modules[m] = None  # import_module -> ImportError, transformers keeps its torch implementation


def apply_switches(cfg: dict) -> None:
    if cfg.get("block_kernels"):
        block_kernels()
    if cfg.get("allow_math_sdp"):
        from . import sft

        def _gqa_repeat_only():
            import transformers.integrations.sdpa_attention as sdpa

            sdpa.use_gqa_in_sdpa = lambda *a, **k: False

        sft._sdpa_without_math_fallback = _gqa_repeat_only


def kernel_impls() -> dict:
    """module.name of the functions transformers bound for the Qwen3.5 gated-delta / conv ops."""
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as mq
    except ImportError:
        return {}
    out = {}
    for n in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn"):
        fn = getattr(mq, n, None)
        code = getattr(fn, "__code__", None)
        cells = dict(zip(code.co_freevars, (c.cell_contents for c in fn.__closure__ or ()))) if code else {}
        impl = cells.get("implementation", fn)
        out[n] = f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', '?')}"
    return out


def _loss(model, d: dict, device):
    """Same loss as lmlib.sft.train: logits only where a target token is predicted, mean over target tokens."""
    import torch

    n_tgt = sum(l != -100 for l in d["labels"])
    ids = torch.tensor([d["input_ids"]], device=device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        logits = model(input_ids=ids, logits_to_keep=n_tgt + 1).logits[:, :-1].float()
    tgt = torch.tensor([d["labels"][-n_tgt:]], device=device)
    return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)


def _peak_gb() -> float:
    import torch

    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:600]}"


def _percentile(xs: list[int], q: float) -> int:
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def probe(cfg: dict) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import sft

    device = cfg.get("device", "cuda:0")
    rep = {"model": cfg["model"], "block_kernels": bool(cfg.get("block_kernels")), "allow_math_sdp": bool(cfg.get("allow_math_sdp"))}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
    sft._sdpa_without_math_fallback()
    model, info = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg.get("revision"), device_map={"": device},
                                                       attn_implementation="sdpa", dtype=getattr(torch, cfg.get("dtype", "float16")),
                                                       output_loading_info=True)
    rep.update(load_s=round(time.time() - t0, 1), cls=type(model).__name__, params=sum(p.numel() for p in model.parameters()),
               missing_keys=len(info.get("missing_keys", [])), missing_head=sorted(info.get("missing_keys", []))[:5],
               kernels=kernel_impls(), vram_after_load_gb=_peak_gb())
    examples = [json.loads(l) for l in open(cfg["examples_path"], encoding="utf-8")]
    data = [sft.tokenize(e, tok, 10**9) for e in examples]
    lens = sorted(len(d["input_ids"]) for d in data)
    max_len = int(cfg.get("max_len", 8192))
    rep["tokens"] = {"n": len(lens), "p50": _percentile(lens, 0.5), "p95": _percentile(lens, 0.95), "max": lens[-1],
                     "over_max_len": sum(n > max_len for n in lens), "total": sum(lens)}
    model.eval()
    try:  # base model, no LoRA: finite and sane (fp16 overflow / unloaded weights show up here)
        with torch.no_grad():
            rep["base_losses"] = [round(float(_loss(model, data[i], device)), 4) for i in cfg["probe_ids"]]
    except Exception as e:
        rep["base_error"] = _err(e)
        return rep
    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32), lora_dropout=cfg.get("lora_dropout", 0.05),
                                             target_modules=cfg["target_modules"], task_type="CAUSAL_LM"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    rep["lora_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rep["lora_modules"] = sorted({n.split(".lora_A")[0].split(".")[-1] for n, p in model.named_parameters() if p.requires_grad and ".lora_A" in n})
    model.train()
    fit = sorted((i for i, d in enumerate(data) if len(d["input_ids"]) <= max_len), key=lambda i: len(data[i]["input_ids"]))
    rep["fwd_bwd"] = {}
    for tag, i in (("p95", fit[min(len(fit) - 1, int(0.95 * len(fit)))]), ("max", fit[-1])):
        r = {"tokens": len(data[i]["input_ids"])}
        try:
            times = []
            for _ in range(2):  # the first call also compiles / autotunes Triton kernels
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                t = time.time()
                loss = _loss(model, data[i], device)
                loss.backward()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append(round(time.time() - t, 2))
                grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                r["grads_finite"] = bool(grads) and all(torch.isfinite(g).all().item() for g in grads)
                model.zero_grad(set_to_none=True)
            r.update(loss=round(float(loss), 4), s=times, peak_gb=_peak_gb())
        except Exception as e:
            r["error"] = _err(e)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rep["fwd_bwd"][tag] = r
    return rep


def train_cmd(cfg: dict) -> dict:
    import torch

    from .sft import train

    examples = [json.loads(l) for l in open(cfg["examples_path"], encoding="utf-8")]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    s = train(cfg, examples, log=lambda *x: print(*x, flush=True))
    s.pop("model", None)
    steps = max(int(s["global_step"]), 1)
    losses = json.loads((Path(cfg["out_dir"]) / "train_summary.json").read_text())["last_losses"]
    return dict(s, s_per_step=round(s["session_s"] / steps, 1), peak_gb=_peak_gb(), kernels=kernel_impls(),
                losses_finite=all(l == l and abs(l) != float("inf") for l in losses))


def merge_for_vllm(base: str, ckpt_dirs: list, out: Path, revision: str | None = None) -> dict:
    """LoRA merged into the text-only model, then written over a copy of the original Qwen3_5ForConditionalGeneration
    checkpoint (configs, tokenizer, vision and mtp tensors untouched) so vLLM loads it exactly like lm-B-011."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    from .sft import latest_checkpoint

    ck = latest_checkpoint(ckpt_dirs)
    if ck is None:
        raise FileNotFoundError(f"no complete ckpt-* under {ckpt_dirs}")
    src = Path(base) if Path(base).is_dir() else Path(snapshot_download(base, revision=revision))
    m = AutoModelForCausalLM.from_pretrained(str(src), dtype=torch.float16)
    m = get_peft_model(m, LoraConfig.from_pretrained(str(ck)))
    set_peft_model_state_dict(m, torch.load(ck / "adapter_state.pt", map_location="cpu"))
    m = m.merge_and_unload()
    merged = {"model.language_model." + k[len("model."):]: v for k, v in m.state_dict().items() if k.startswith("model.")}
    del m
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, out / f.name)
    used, changed = set(), 0
    for shard in sorted(src.glob("*.safetensors")):
        t = load_file(str(shard))
        for k in t:
            if k in merged:
                new = merged[k].to(torch.float16).contiguous()
                changed += int(not torch.equal(new, t[k].to(torch.float16)))
                t[k] = new
                used.add(k)
        save_file(t, str(out / shard.name), metadata={"format": "pt"})
        del t
    missing = sorted(set(merged) - used)
    return {"ckpt": str(ck), "out": str(out), "replaced": len(used), "changed": changed, "n_missing": len(missing), "missing_head": missing[:5]}


def vllm_check(cfg: dict) -> dict:
    from .agent import parse_action
    from .llm import VLLM

    ex = [json.loads(l) for l in open(cfg["examples_path"], encoding="utf-8")]
    t = time.time()
    llm = VLLM(**cfg["llm"])
    load_s = round(time.time() - t, 1)
    t = time.time()
    outs = llm.generate([e["messages"] for e in ex], int(cfg.get("max_tokens", 256)))
    gen_s = time.time() - t
    valid = name = exact = 0
    samples = []
    for e, o in zip(ex, outs):
        kind, n, args = parse_action(o.text)
        gold = parse_action(e["target"])
        valid += kind != "invalid"
        name += kind == gold[0] and n == gold[1]
        exact += (kind, n, args) == gold
        if len(samples) < 4:
            samples.append({"target": e["target"][:200], "output": o.text[:200], "finish": o.finish})
    k = max(len(ex), 1)
    return {"n": len(ex), "load_s": load_s, "s_per_prompt": round(gen_s / k, 2), "valid_json": round(valid / k, 3),
            "name_match": round(name / k, 3), "exact_match": round(exact / k, 3), "finish": sorted({o.finish for o in outs}),
            "samples": samples}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe", "train", "merge", "vllm"])
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    apply_switches(cfg)
    t = time.time()
    try:
        if a.cmd == "probe":
            rep = probe(cfg)
        elif a.cmd == "train":
            rep = train_cmd(cfg)
        elif a.cmd == "merge":
            rep = merge_for_vllm(cfg["model"], cfg["ckpt_dirs"], Path(cfg["merged_dir"]), cfg.get("revision"))
        else:
            rep = vllm_check(cfg)
        rep["ok"] = not any(k in rep for k in ("error", "base_error"))
    except Exception as e:
        traceback.print_exc()
        rep = {"ok": False, "error": _err(e)}
    rep.update(cmd=a.cmd, wall_s=round(time.time() - t, 1))
    Path(cfg["report_path"]).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False)[:3000], flush=True)


if __name__ == "__main__":
    main()
