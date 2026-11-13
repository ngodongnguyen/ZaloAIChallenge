"""lm-sft-041: lmlib.sft.train on two GPUs (one model replica per GPU), same optimizer step as one GPU.

    torchrun --standalone --nproc_per_node=2 -m lmlib.q35ddp --config cfg.json

Each optimizer step takes the same `grad_accum` examples of the fixed per-epoch permutation as lmlib.sft; rank r runs
examples r, r+W, ... of them. The loss of every example is divided by the target-token count of the whole step, so the
sum of the ranks' LoRA gradients (all_reduce SUM) is the single-GPU gradient; clip / scaler / AdamW then run identically
on every rank and the replicas stay equal. Only the small LoRA gradients cross PCIe (no NVLink on T4 x2).
Checkpoints (rank 0) use the lmlib.sft format and config hash, so they resume across Kaggle sessions and merge with
lmlib.qwen35smoke.merge_for_vllm. Stop decisions (wallclock / session step limit) come from rank 0 so ranks never diverge.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from .common import atomic_write_json, config_hash
from .sft import _sdpa_without_math_fallback, latest_checkpoint, save_checkpoint, tokenize

HASH_IGNORE = ("out_dir", "resume_dirs", "wallclock_s", "ckpt_every_min", "max_steps_this_session", "init_adapter")


def _dist():
    import torch
    import torch.distributed as dist

    if "RANK" not in os.environ:
        return None, 0, 1
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group(backend)
    return dist, dist.get_rank(), dist.get_world_size()


def train_ddp(cfg: dict, examples: list[dict], model=None, tok=None, log=print) -> dict:
    """Same cfg keys as lmlib.sft.train. `model`/`tok` are for CPU tests (tiny model, gloo)."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    dist, rank, world = _dist()
    say = log if rank == 0 else (lambda *_: None)
    out_dir = Path(cfg["out_dir"])
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    chash = config_hash(cfg, ignore=HASH_IGNORE)
    device = torch.device(f"cuda:{torch.cuda.current_device()}") if torch.cuda.is_available() else torch.device("cpu")
    if model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
        _sdpa_without_math_fallback()
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg.get("revision"), attn_implementation="sdpa",
                                                     device_map={"": device.index if device.type == "cuda" else "cpu"},
                                                     torch_dtype=getattr(torch, cfg.get("torch_dtype", "float16")))
        if cfg.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32), lora_dropout=cfg.get("lora_dropout", 0.05),
                      target_modules=cfg["target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 master weights for LoRA; fp16 autocast for the forward
    if dist:  # identical LoRA init on every rank
        for p in model.parameters():
            if p.requires_grad:
                dist.broadcast(p.data, 0)
    data = [x for x in (tokenize(e, tok, int(cfg.get("max_len", 8192))) for e in examples) if x is not None]
    say(f"[ddp] world {world}; {len(data)}/{len(examples)} examples fit max_len")
    accum = int(cfg.get("grad_accum", 16))
    steps_per_epoch = math.ceil(len(data) / accum)
    total = int(cfg.get("max_steps") or steps_per_epoch * int(cfg.get("epochs", 1)))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 1e-4)), weight_decay=0.0)
    warm = max(1, int(total * float(cfg.get("warmup_ratio", 0.03))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(total - warm, 1)))
    scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None
    state = {"global_step": 0, "epoch": 0, "cursor": 0, "losses": [], "config_hash": chash}
    ck = latest_checkpoint([out_dir] + list(cfg.get("resume_dirs", [])))
    if ck is not None:
        st = torch.load(ck / "training_state.pt", map_location="cpu", weights_only=False)
        if st["config_hash"] != chash:
            raise RuntimeError(f"checkpoint {ck} was made with another config ({st['config_hash']} != {chash})")
        set_peft_model_state_dict(model, torch.load(ck / "adapter_state.pt", map_location="cpu"))
        opt.load_state_dict(st["optimizer"]); sched.load_state_dict(st["scheduler"])
        if scaler and st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        state = {k: st[k] for k in ("global_step", "epoch", "cursor", "losses", "config_hash")}
        say(f"[ddp] resumed from {ck} at step {state['global_step']} epoch {state['epoch']} cursor {state['cursor']}")
    elif cfg.get("init_adapter"):
        init = latest_checkpoint([cfg["init_adapter"]])
        if init is None:
            raise FileNotFoundError(f"init_adapter: no complete ckpt-* under {cfg['init_adapter']}")
        loaded = set_peft_model_state_dict(model, torch.load(init / "adapter_state.pt", map_location="cpu"))
        if getattr(loaded, "unexpected_keys", None):
            raise RuntimeError(f"init_adapter: unexpected keys {list(loaded.unexpected_keys)[:3]}")
        # lora_B starts at zero, so an all-zero lora_B after loading means nothing was loaded
        if not any(float(p.abs().sum()) > 0 for n, p in model.named_parameters() if "lora_B" in n):
            raise RuntimeError("init_adapter: lora_B is still zero after loading")
        say(f"[ddp] warm start from {init} (adapter weights only, fresh optimizer / schedule)")
    # dropout differs per rank and per session; the data order does not (permutation seeded by epoch)
    torch.manual_seed(seed * 1000 + 17 * state["global_step"] + rank)
    model.train()
    t0 = last_ck = time.time()
    wall = float(cfg.get("wallclock_s", 3.5 * 3600))
    session_limit = cfg.get("max_steps_this_session")
    session_steps = 0
    stop_reason = "finished"
    step_times = []
    while state["global_step"] < total:
        perm = np.random.RandomState(seed + state["epoch"]).permutation(len(data)).tolist()
        while state["cursor"] < len(perm) and state["global_step"] < total:
            ts = time.time()
            idx = perm[state["cursor"]: state["cursor"] + accum]
            tot_tok = sum(sum(l != -100 for l in data[i]["labels"]) for i in idx)
            loss_sum = 0.0
            for i in idx[rank::world]:
                ids = torch.tensor([data[i]["input_ids"]], device=device)
                n_tgt = sum(l != -100 for l in data[i]["labels"])
                with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    logits = model(input_ids=ids, logits_to_keep=n_tgt + 1).logits[:, :-1].float()
                tgt = torch.tensor([data[i]["labels"][-n_tgt:]], device=device)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                                                         reduction="sum") / max(tot_tok, 1)
                (scaler.scale(loss) if scaler else loss).backward()
                loss_sum += float(loss)
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            if dist:
                flat = torch.cat([p.grad.reshape(-1) for p in params])
                dist.all_reduce(flat)
                o = 0
                for p in params:
                    n = p.numel(); p.grad.copy_(flat[o:o + n].view_as(p)); o += n
                stat = torch.tensor([loss_sum], device=device, dtype=torch.float64)
                dist.all_reduce(stat)
                loss_sum = float(stat[0])
            if scaler:
                scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            if scaler:
                scaler.step(opt); scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            state["cursor"] += len(idx)
            state["global_step"] += 1
            session_steps += 1
            state["losses"].append(round(loss_sum, 5))
            step_times.append(time.time() - ts)
            if state["global_step"] % 10 == 0:
                say(f"[ddp] step {state['global_step']}/{total} loss {loss_sum:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{time.time() - t0:.0f}s ({sum(step_times[-10:]) / len(step_times[-10:]):.0f} s/step)")
            flags = torch.tensor([float(time.time() - t0 > wall),
                                  float(bool(session_limit) and session_steps >= int(session_limit or 0)),
                                  float(time.time() - last_ck > 60 * float(cfg.get("ckpt_every_min", 20)))], device=device)
            if dist:
                dist.broadcast(flags, 0)  # rank 0 decides; every rank follows
            due = state["global_step"] % int(cfg.get("ckpt_every_steps", 50)) == 0 or bool(flags[2])
            stop = bool(flags[0]) or bool(flags[1])
            if due or stop:
                if rank == 0:
                    save_checkpoint(out_dir, model, opt, sched, scaler, state)
                if dist:
                    dist.barrier()
                last_ck = time.time()
            if stop:
                stop_reason = "wallclock" if flags[0] else "session_step_limit"
                break
        if stop_reason != "finished":
            break
        if state["cursor"] >= len(data):
            state["epoch"] += 1
            state["cursor"] = 0
    if stop_reason == "finished":
        if rank == 0:
            save_checkpoint(out_dir, model, opt, sched, scaler, state)
        if dist:
            dist.barrier()
    summary = {"stop_reason": stop_reason, "global_step": state["global_step"], "total_steps": total, "epoch": state["epoch"],
               "examples": len(data), "world_size": world, "last_losses": state["losses"][-10:],
               "session_s": round(time.time() - t0, 1), "session_steps": session_steps,
               "s_per_step": round(sum(step_times) / max(len(step_times), 1), 1), "config_hash": chash}
    if torch.cuda.is_available():
        summary["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if rank == 0:
        atomic_write_json(out_dir / "train_summary.json", summary)
    if dist:
        dist.barrier()
        dist.destroy_process_group()
    summary["model"] = model
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    with open(cfg["examples_path"], encoding="utf-8") as f:
        examples = [json.loads(l) for l in f if l.strip()]
    s = train_ddp(cfg, examples, log=lambda *x: print(*x, flush=True))
    s.pop("model", None)
    if int(os.environ.get("RANK", 0)) == 0:
        print(json.dumps(s, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()