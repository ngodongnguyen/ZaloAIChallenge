"""lm-sft-107: DPO on the lm-B-103 on-policy pairs (gold step target = chosen, wrong answer of 096 = rejected), LoRA
warm-started from 096, plus an NLL term on chosen (RPO / IPR, https://arxiv.org/abs/2404.19733), on two GPUs.

    torchrun --standalone --nproc_per_node=2 -m lmlib.dpo --config cfg.json

Reference model = the 096 LoRA before any update. Phase 1: every rank scores its pairs (r, r+W, ...) in eval mode without
grad and appends the summed target log-probs to ref.rank<r>.jsonl (resumable, also read back from `resume_dirs`, so a
second Kaggle session never recomputes them with an already trained adapter). Phase 2 follows lmlib.q35ddp: one optimizer
step = `grad_accum` pairs of a fixed permutation, rank r runs pairs r, r+W, ... of them, LoRA gradients are all-reduced
(SUM of per-pair losses divided by the step's pair count), clip / scaler / AdamW identical on every rank. Per pair:

    loss = -logsigmoid(beta * ((pc - rc) - (pr - rr))) + rpo_alpha * NLL(chosen) / n_chosen_tokens

pc/pr policy, rc/rr reference summed log-probs of the chosen / rejected target tokens. lora_dropout 0 so train-mode
log-probs at step 0 equal the reference ones. Checkpoints use the lmlib.sft format (merge with lmlib.qwen35smoke).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from pathlib import Path

from .common import atomic_write_json, config_hash
from .q35ddp import _dist
from .sft import _sdpa_without_math_fallback, latest_checkpoint, save_checkpoint, tokenize

HASH_IGNORE = ("out_dir", "resume_dirs", "wallclock_s", "ckpt_every_min", "max_steps_this_session", "init_adapter")


def encode(pairs: list[dict], tok, max_len: int) -> list[dict]:
    """pairs: {id, messages, chosen, rejected} -> token ids of both answers after the same prompt; too long -> dropped."""
    out = []
    for p in pairs:
        c = tokenize({"messages": p["messages"], "target": p["chosen"]}, tok, max_len)
        r = tokenize({"messages": p["messages"], "target": p["rejected"]}, tok, max_len)
        if c is None or r is None:
            continue
        nc, nr = sum(l != -100 for l in c["labels"]), sum(l != -100 for l in r["labels"])
        out.append({"id": p["id"], "chosen": c["input_ids"], "n_chosen": nc, "rejected": r["input_ids"], "n_rejected": nr})
    return out


def target_logp(model, ids: list[int], n_tgt: int, device):
    """Summed log-prob of the last n_tgt tokens and their count (same logits_to_keep path as lmlib.q35ddp)."""
    import torch

    x = torch.tensor([ids], device=device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        logits = model(input_ids=x, logits_to_keep=n_tgt + 1).logits[:, :-1].float()
    tgt = torch.tensor([ids[-n_tgt:]], device=device)
    return torch.log_softmax(logits, -1).gather(-1, tgt.unsqueeze(-1)).sum()


def read_ref(paths) -> dict:
    ref = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut by the end of a session
                    continue
                ref[r["id"]] = (r["chosen"], r["rejected"])
    return ref


def ref_files(cfg: dict) -> list[str]:
    found = glob.glob(str(Path(cfg["out_dir"]) / "ref.rank*.jsonl"))
    for d in cfg.get("resume_dirs", []):
        found += glob.glob(str(Path(d) / "**" / "ref.rank*.jsonl"), recursive=True)
    return sorted(set(found))


def train_dpo(cfg: dict, pairs: list[dict], model=None, tok=None, log=print) -> dict:
    """`model`/`tok` are for CPU tests (tiny model, gloo)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    dist, rank, world = _dist()
    say = log if rank == 0 else (lambda *_: None)
    out_dir = Path(cfg["out_dir"])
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
    lcfg = LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32), lora_dropout=cfg.get("lora_dropout", 0.0),
                      target_modules=cfg["target_modules"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    data = encode(pairs, tok, int(cfg.get("max_len", 8192)))
    say(f"[dpo] world {world}; {len(data)}/{len(pairs)} pairs fit max_len")
    accum = int(cfg.get("grad_accum", 16))
    total = int(cfg.get("max_steps") or math.ceil(len(data) / accum) * int(cfg.get("epochs", 1)))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 2e-5)), weight_decay=0.0)
    warm = max(1, int(total * float(cfg.get("warmup_ratio", 0.1))))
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
        say(f"[dpo] resumed from {ck} at step {state['global_step']} cursor {state['cursor']}")
    else:
        init = latest_checkpoint([cfg["init_adapter"]])
        if init is None:
            raise FileNotFoundError(f"init_adapter: no complete ckpt-* under {cfg['init_adapter']}")
        loaded = set_peft_model_state_dict(model, torch.load(init / "adapter_state.pt", map_location="cpu"))
        if getattr(loaded, "unexpected_keys", None):
            raise RuntimeError(f"init_adapter: unexpected keys {list(loaded.unexpected_keys)[:3]}")
        if not any(float(p.abs().sum()) > 0 for n, p in model.named_parameters() if "lora_B" in n):
            raise RuntimeError("init_adapter: lora_B is still zero after loading")
        say(f"[dpo] warm start from {init} (reference = this adapter)")

    # Phase 1: reference log-probs with the untouched 096 adapter
    ref = read_ref(ref_files(cfg))
    mine = [d for i, d in enumerate(data) if i % world == rank and d["id"] not in ref]
    if mine and ck is not None:
        raise RuntimeError(f"{len(mine)} pairs have no reference log-prob but training already started ({ck})")
    t0 = time.time()
    if mine:
        model.eval()
        with torch.no_grad(), open(out_dir / f"ref.rank{rank}.jsonl", "a", encoding="utf-8") as f:
            for j, d in enumerate(mine):
                rc = float(target_logp(model, d["chosen"], d["n_chosen"], device))
                rr = float(target_logp(model, d["rejected"], d["n_rejected"], device))
                f.write(json.dumps({"id": d["id"], "chosen": rc, "rejected": rr}) + "\n"); f.flush()
                if (j + 1) % 50 == 0:
                    say(f"[dpo] ref {j + 1}/{len(mine)} {time.time() - t0:.0f}s")
    if dist:
        dist.barrier()
    ref = read_ref(ref_files(cfg))
    missing = [d["id"] for d in data if d["id"] not in ref]
    if missing:
        raise RuntimeError(f"reference log-prob missing for {len(missing)} pairs, e.g. {missing[:3]}")
    if rank == 0 and not glob.glob(str(out_dir / "ref.rank*.jsonl")):  # later session: keep a copy in this output too
        (out_dir / "ref.rank-all.jsonl").write_text("".join(json.dumps({"id": k, "chosen": c, "rejected": r}) + "\n"
                                                            for k, (c, r) in sorted(ref.items())), encoding="utf-8")
    ref_s = round(time.time() - t0, 1)
    say(f"[dpo] reference ready for {len(data)} pairs ({ref_s}s this session)")

    # Phase 2: DPO + NLL(chosen)
    beta, alpha = float(cfg.get("beta", 0.1)), float(cfg.get("rpo_alpha", 1.0))
    torch.manual_seed(seed * 1000 + 17 * state["global_step"] + rank)
    model.train()
    t0 = last_ck = time.time()
    wall = float(cfg.get("wallclock_s", 3.5 * 3600))
    session_limit = cfg.get("max_steps_this_session")
    session_steps, stop_reason, step_times, stats = 0, "finished", [], []
    while state["global_step"] < total:
        perm = np.random.RandomState(seed + state["epoch"]).permutation(len(data)).tolist()
        while state["cursor"] < len(perm) and state["global_step"] < total:
            ts = time.time()
            idx = perm[state["cursor"]: state["cursor"] + accum]
            acc = torch.zeros(4, device=device, dtype=torch.float64)  # loss, dpo loss, reward accuracy, margin (summed)
            for i in idx[rank::world]:
                d = data[i]
                rc, rr = ref[d["id"]]
                pc = target_logp(model, d["chosen"], d["n_chosen"], device)
                pr = target_logp(model, d["rejected"], d["n_rejected"], device)
                margin = beta * ((pc - rc) - (pr - rr))
                dpo = -F.logsigmoid(margin)
                loss = (dpo - alpha * pc / d["n_chosen"]) / len(idx)
                (scaler.scale(loss) if scaler else loss).backward()
                acc += torch.tensor([float(loss) * len(idx), float(dpo), float(margin > 0), float(margin)], device=device, dtype=torch.float64)
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            if dist:
                flat = torch.cat([p.grad.reshape(-1) for p in params])
                dist.all_reduce(flat)
                o = 0
                for p in params:
                    n = p.numel(); p.grad.copy_(flat[o:o + n].view_as(p)); o += n
                dist.all_reduce(acc)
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
            loss, dpo, racc, marg = (float(x) / len(idx) for x in acc)
            state["losses"].append(round(loss, 5))
            stats.append({"step": state["global_step"], "loss": round(loss, 5), "dpo": round(dpo, 5), "reward_acc": round(racc, 4),
                          "margin": round(marg, 4)})
            step_times.append(time.time() - ts)
            if state["global_step"] % 5 == 0:
                say(f"[dpo] step {state['global_step']}/{total} loss {loss:.4f} dpo {dpo:.4f} acc {racc:.2f} margin {marg:.3f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s ({sum(step_times[-5:]) / len(step_times[-5:]):.0f} s/step)")
            flags = torch.tensor([float(time.time() - t0 > wall),
                                  float(bool(session_limit) and session_steps >= int(session_limit or 0)),
                                  float(time.time() - last_ck > 60 * float(cfg.get("ckpt_every_min", 20)))], device=device)
            if dist:
                dist.broadcast(flags, 0)
            due = state["global_step"] % int(cfg.get("ckpt_every_steps", 10)) == 0 or bool(flags[2])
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
    summary = {"stop_reason": stop_reason, "global_step": state["global_step"], "total_steps": total, "pairs": len(data),
               "world_size": world, "last_losses": state["losses"][-10:], "ref_s": ref_s, "session_s": round(time.time() - t0, 1),
               "session_steps": session_steps, "s_per_step": round(sum(step_times) / max(len(step_times), 1), 1),
               "first_stats": stats[:3], "last_stats": stats[-3:], "config_hash": chash}
    if torch.cuda.is_available():
        summary["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if rank == 0:
        atomic_write_json(out_dir / "train_summary.json", summary)
        with open(out_dir / "dpo_stats.jsonl", "a", encoding="utf-8") as f:
            f.write("".join(json.dumps(s) + "\n" for s in stats))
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
    with open(cfg["pairs_path"], encoding="utf-8") as f:
        pairs = [json.loads(l) for l in f if l.strip()]
    s = train_dpo(cfg, pairs, log=lambda *x: print(*x, flush=True))
    s.pop("model", None)
    if int(os.environ.get("RANK", 0)) == 0:
        print(json.dumps(s, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
