"""Round-2 SFT/LoRA on real train trajectories, with exact resume across Kaggle sessions.

Examples: for every train_fit sample and every step k of label.tool_calls, the agent prompt (same builder as
inference, real tool_results of earlier steps) -> target JSON of call k; then -> {"done": true} unless the last call
is sys.ask_missing_info. Loss on the target tokens only.

Checkpoint (every `ckpt_every_steps` optimizer steps or `ckpt_every_min` minutes): LoRA adapter, optimizer, scheduler,
grad scaler, RNG states, epoch / cursor in the fixed per-epoch permutation, global step, loss log, config hash.
Written to ckpt-XXXXXX.partial, checksummed, COMPLETE marker, then renamed; the latest two are kept. Base weights are
never copied into checkpoints.

Warm start (`init_adapter`): with no checkpoint of its own, the run loads the LoRA weights of the newest complete
checkpoint under that path (another run) and trains with a fresh optimizer and schedule. Its own checkpoints then
resume exactly as usual; the path is not part of the config hash (mount paths change between sessions).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path

from .agent import Catalog, build_messages
from .asr import gold_texts
from .common import atomic_write_json, config_hash, sha256_file


def _shuffle_apps(r: dict, rng: random.Random, drop_p: float) -> dict:
    """Answer-preserving app augmentation: shuffle the installed apps and drop each app that neither the gold calls nor
    the history use with probability drop_p (the tool list order and size change, the right answer does not)."""
    inst = r["context"].get("installed_apps", {})
    used = {c["name"].split(".")[0] for c in r["label"]["tool_calls"]}
    used |= {str((c.get("arguments") or {}).get("tool_name", "")).split(".")[0] for c in r["label"]["tool_calls"]}
    used |= {c.get("name", "").split(".")[0] for t in r.get("history", []) if t.get("role") == "assistant"
             for c in t.get("tool_calls") or [] if isinstance(c, dict)}
    names = [a for a in inst if a in used or rng.random() >= drop_p]
    rng.shuffle(names)
    return dict(r, context=dict(r["context"], installed_apps={a: inst[a] for a in names}))


ORDER_WORDS = re.compile(r"đầu tiên|thứ nhất|thứ hai|thứ ba|thứ tư|cuối|trên cùng|dưới cùng|số một|số hai|số ba|cái trên|cái dưới", re.I)


def _shuffle_lists(result, rng: random.Random):
    """Answer-preserving order change of a tool result: only its top-level lists of records move."""
    if not isinstance(result, dict):
        return result
    return {k: rng.sample(v, len(v)) if isinstance(v, list) and len(v) > 1 and all(isinstance(x, dict) for x in v) else v for k, v in result.items()}


def _says_position(r: dict) -> bool:
    return any(ORDER_WORDS.search(t.get("audio_text") or "") for t in [r] + [h for h in r.get("history", []) if h.get("role") == "user"])


def oversample(rows: list[dict], ask: int = 1, calls4: int = 1) -> list[dict]:
    """Repeat the samples the model is weak on: label ending with sys.ask_missing_info `ask` times, 4+ calls `calls4`
    times. Copies get an id suffix (~k), so their augmentation / transcript draw differs from the original."""
    out = []
    for r in rows:
        c = r["label"]["tool_calls"]
        k = ask if c and c[-1]["name"] == "sys.ask_missing_info" else calls4 if len(c) >= 4 else 1
        out += [r] + [dict(r, id=f"{r['id']}~{j}") for j in range(1, k)]
    return out


def build_examples(rows: list[dict], catalog: Catalog, result_chars: int = 1500, texts: dict | None = None,
                   asr_prob: float | None = None, aug: bool = False, drop_p: float = 0.3, seed: int = 0, shuffle_p: float = 0.0) -> list[dict]:
    """texts: {audio path: transcript} for the prompts (an ASR cache); None or a missing audio -> gold audio_text.
    asr_prob: None -> every sample uses `texts`; p -> each sample (seeded by id) uses the ASR transcripts with
    probability p and the gold ones otherwise, for its final request and history alike.
    aug: shuffle / drop unused installed apps per sample (_shuffle_apps), seeded by id.
    shuffle_p: probability that a sample's tool results list their records in another order, unless a turn names a position."""
    gold = gold_texts(rows)
    asr = {**gold, **(texts or {})}
    have_asr = texts is not None
    out = []
    for r in rows:
        rng = random.Random(f"{seed}:{r['id']}")
        use_asr = have_asr and (asr_prob is None or rng.random() < asr_prob)
        texts = asr if use_asr else gold
        if aug:
            r = _shuffle_apps(r, rng, drop_p)
        request = texts.get(r["audio"], r["audio_text"])
        calls, results = r["label"]["tool_calls"], r["label"]["tool_results"]
        if shuffle_p and rng.random() < shuffle_p and not _says_position(r):
            results = [_shuffle_lists(x, rng) for x in results]
            r = dict(r, history=[dict(t, tool_results=[_shuffle_lists(x, rng) for x in t["tool_results"]]) if t.get("tool_results") else t for t in r.get("history", [])])
        steps = []
        for k, c in enumerate(calls):
            out.append({"id": f"{r['id']}#{k}", "messages": build_messages(r, request, catalog, texts, list(steps), result_chars),
                        "target": json.dumps({"name": c["name"], "arguments": c.get("arguments") or {}}, ensure_ascii=False)})
            steps.append({"kind": "call", "name": c["name"], "arguments": c.get("arguments") or {}, "result": results[k] if k < len(results) else {}})
        if not calls or calls[-1]["name"] != "sys.ask_missing_info":
            out.append({"id": f"{r['id']}#done", "messages": build_messages(r, request, catalog, texts, list(steps), result_chars),
                        "target": '{"done": true}'})
    return out


def tokenize(ex: dict, tok, max_len: int, thinking: bool = False):
    try:
        prompt = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        prompt = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(ex["target"] + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
    if len(p) + len(t) > max_len:
        return None
    return {"input_ids": p + t, "labels": [-100] * len(p) + t}


def _rng_state():
    import numpy as np
    import torch

    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    import numpy as np
    import torch

    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def latest_checkpoint(dirs) -> Path | None:
    found = []
    for d in dirs:
        for p in glob.glob(str(Path(d) / "**" / "ckpt-*"), recursive=True):
            p = Path(p)
            if p.is_dir() and not p.name.endswith(".partial") and (p / "COMPLETE").exists():
                found.append((int(p.name.split("-")[1]), p))
    return max(found)[1] if found else None


def save_checkpoint(out_dir: Path, model, opt, sched, scaler, state: dict, keep: int = 2) -> Path:
    import torch
    from peft import get_peft_model_state_dict

    final = out_dir / f"ckpt-{state['global_step']:06d}"
    tmp = final.with_name(final.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(get_peft_model_state_dict(model), tmp / "adapter_state.pt")
    model.peft_config["default"].save_pretrained(str(tmp))
    torch.save({"optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "scaler": scaler.state_dict() if scaler else None,
                "rng": _rng_state(), **state}, tmp / "training_state.pt")
    sums = {p.name: sha256_file(p) for p in sorted(tmp.iterdir())}
    atomic_write_json(tmp / "checksums.json", sums)
    (tmp / "COMPLETE").write_text(state["config_hash"])
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    ckpts = sorted(p for p in out_dir.glob("ckpt-*") if p.is_dir() and not p.name.endswith(".partial"))
    for old in ckpts[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    return final


def _sdpa_without_math_fallback():
    """T4 (sm75) has no flash / cuDNN SDPA, and the mem-efficient kernel rejects GQA (Qwen3-4B: 32 q / 8 kv heads), so
    transformers' enable_gqa=True fell back to the math kernel: 32 x L x L fp16 scores per layer (1.5 GiB at ~5k
    tokens) -> OOM in backward (lm-sft-013). Repeat K/V in transformers instead (mem-efficient kernel), and disable the
    math kernel so any other fallback fails loudly instead of eating the GPU."""
    import torch
    import transformers.integrations.sdpa_attention as sdpa

    sdpa.use_gqa_in_sdpa = lambda *a, **k: False
    torch.backends.cuda.enable_math_sdp(False)


def train(cfg: dict, examples: list[dict] | None = None, model=None, tok=None, log=print) -> dict:
    """cfg keys: model, revision, load_in_4bit, max_len, lora_r, lora_alpha, lora_dropout, target_modules, lr,
    warmup_ratio, epochs, micro_batch (1), grad_accum, max_steps, seed, ckpt_every_steps, ckpt_every_min,
    wallclock_s, out_dir, resume_dirs, gradient_checkpointing, init_adapter."""
    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    chash = config_hash(cfg, ignore=("out_dir", "resume_dirs", "wallclock_s", "ckpt_every_min", "max_steps_this_session", "init_adapter"))
    if model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
        _sdpa_without_math_fallback()
        kw = {"revision": cfg.get("revision"), "device_map": {"": 0}, "attn_implementation": "sdpa"}
        if cfg.get("load_in_4bit"):
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else:
            kw["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(cfg["model"], **kw)
        if cfg.get("load_in_4bit"):
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.get("gradient_checkpointing", True))
        elif cfg.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg.get("lora_r", 16), lora_alpha=cfg.get("lora_alpha", 32), lora_dropout=cfg.get("lora_dropout", 0.05),
                      target_modules=cfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]), task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 master weights for LoRA; fp16 autocast for the forward
    data = [x for x in (tokenize(e, tok, int(cfg.get("max_len", 8192))) for e in examples) if x is not None]
    log(f"[sft] {len(data)}/{len(examples)} examples fit max_len")
    accum = int(cfg.get("grad_accum", 16))
    steps_per_epoch = math.ceil(len(data) / accum)
    total = int(cfg.get("max_steps") or steps_per_epoch * int(cfg.get("epochs", 1)))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg.get("lr", 1e-4)), weight_decay=0.0)
    warm = max(1, int(total * float(cfg.get("warmup_ratio", 0.03))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(total - warm, 1)))
    use_scaler = torch.cuda.is_available() and not cfg.get("load_in_4bit_bf16", False)
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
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
        _set_rng_state(st["rng"])
        state = {k: st[k] for k in ("global_step", "epoch", "cursor", "losses", "config_hash")}
        log(f"[sft] resumed from {ck} at step {state['global_step']} epoch {state['epoch']} cursor {state['cursor']}")
    elif cfg.get("init_adapter"):
        init = latest_checkpoint([cfg["init_adapter"]])
        if init is None:
            raise FileNotFoundError(f"init_adapter: no complete ckpt-* under {cfg['init_adapter']}")
        set_peft_model_state_dict(model, torch.load(init / "adapter_state.pt", map_location="cpu"))
        log(f"[sft] warm start from {init} (adapter weights only, fresh optimizer / schedule)")
    model.train()
    dev = next(model.parameters()).device
    t0 = last_ck = time.time()
    wall = float(cfg.get("wallclock_s", 3.5 * 3600))
    session_limit = cfg.get("max_steps_this_session")
    session_steps = 0
    stop_reason = "finished"
    while state["global_step"] < total:
        perm = np.random.RandomState(seed + state["epoch"]).permutation(len(data)).tolist()
        while state["cursor"] < len(perm) and state["global_step"] < total:
            idx = perm[state["cursor"] : state["cursor"] + accum]
            tot_tok = sum(sum(l != -100 for l in data[i]["labels"]) for i in idx)
            loss_sum = 0.0
            for i in idx:
                ids = torch.tensor([data[i]["input_ids"]], device=dev)
                n_tgt = sum(l != -100 for l in data[i]["labels"])
                keep = n_tgt + 1  # logits only where a target token is predicted (full-vocab logits of 6k tokens do not fit a T4)
                with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                    logits = model(input_ids=ids, logits_to_keep=keep).logits[:, :-1].float()
                tgt = torch.tensor([data[i]["labels"][-n_tgt:]], device=dev)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum") / max(tot_tok, 1)
                (scaler.scale(loss) if scaler else loss).backward()
                loss_sum += float(loss)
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
            if state["global_step"] % 10 == 0:
                log(f"[sft] step {state['global_step']}/{total} loss {loss_sum:.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
            due = state["global_step"] % int(cfg.get("ckpt_every_steps", 50)) == 0 or time.time() - last_ck > 60 * float(cfg.get("ckpt_every_min", 20))
            stop = time.time() - t0 > wall or (session_limit and session_steps >= int(session_limit))
            if due or stop:
                save_checkpoint(out_dir, model, opt, sched, scaler, state)
                last_ck = time.time()
            if stop:
                stop_reason = "wallclock" if time.time() - t0 > wall else "session_step_limit"
                break
        if stop_reason != "finished":
            break
        if state["cursor"] >= len(data):
            state["epoch"] += 1
            state["cursor"] = 0
    if stop_reason == "finished":
        save_checkpoint(out_dir, model, opt, sched, scaler, state)
    summary = {"stop_reason": stop_reason, "global_step": state["global_step"], "total_steps": total, "epoch": state["epoch"],
               "examples": len(data), "last_losses": state["losses"][-10:], "session_s": round(time.time() - t0, 1), "config_hash": chash}
    atomic_write_json(out_dir / "train_summary.json", summary)
    summary["model"] = model
    return summary


def resume_selftest(out_dir: str, steps: int = 40) -> dict:
    """Tiny random model on CPU/GPU: `steps` straight vs `steps/2` + resume + `steps/2`; losses must agree."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    def fresh():
        torch.manual_seed(0)
        m = LlamaForCausalLM(LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4))
        return m.to("cuda" if torch.cuda.is_available() else "cpu")

    rnd = random.Random(0)
    ex = [{"input_ids": [rnd.randrange(128) for _ in range(24)]} for _ in range(64)]

    class Tok:
        eos_token = ""

        def apply_chat_template(self, m, **k):
            return m[0]["content"]

        def __call__(self, s, add_special_tokens=False):
            return {"input_ids": [int(x) for x in s.split()] if s else []}

    tok = Tok()
    examples = [{"messages": [{"role": "user", "content": " ".join(map(str, e["input_ids"][:12]))}], "target": " ".join(map(str, e["input_ids"][12:]))} for e in ex]
    base = {"max_len": 64, "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"], "lr": 1e-3,
            "grad_accum": 2, "max_steps": steps, "seed": 0, "ckpt_every_steps": 1000, "gradient_checkpointing": False}
    a = train({**base, "out_dir": str(Path(out_dir) / "straight")}, examples, model=fresh(), tok=tok, log=lambda *_: None)
    train({**base, "out_dir": str(Path(out_dir) / "resumed"), "max_steps_this_session": steps // 2}, examples, model=fresh(), tok=tok, log=lambda *_: None)
    b = train({**base, "out_dir": str(Path(out_dir) / "resumed")}, examples, model=fresh(), tok=tok, log=lambda *_: None)
    la = json.loads(json.dumps(a["last_losses"]))
    lb = json.loads(json.dumps(b["last_losses"]))
    diff = max(abs(x - y) for x, y in zip(la, lb))
    return {"straight_last": la, "resumed_last": lb, "max_abs_diff": diff, "ok": diff < 1e-3 and a["global_step"] == b["global_step"] == steps}


def merge_adapter(base_model: str, ckpt: Path, out: Path, revision: str | None = None) -> Path:
    """Base fp16 + LoRA -> merged weights the agent notebook can load as `model`."""
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model, revision=revision)
    m = AutoModelForCausalLM.from_pretrained(base_model, revision=revision, torch_dtype=torch.float16)
    m = get_peft_model(m, LoraConfig.from_pretrained(str(ckpt)))
    set_peft_model_state_dict(m, torch.load(ckpt / "adapter_state.pt", map_location="cpu"))
    m = m.merge_and_unload()
    m.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    return out


def merge_latest(base_model: str, ckpt_dirs, out: Path, revision: str | None = None) -> Path:
    """Merge the newest complete checkpoint found under `ckpt_dirs` (dir or list of dirs) into `out`."""
    ck = latest_checkpoint([ckpt_dirs] if isinstance(ckpt_dirs, (str, Path)) else ckpt_dirs)
    if ck is None:
        raise FileNotFoundError(f"no complete ckpt-* under {ckpt_dirs}")
    print(f"[sft] merging {ck} -> {out}", flush=True)
    return merge_adapter(base_model, ck, Path(out), revision)


def main(argv=None):
    """python -m lmlib.sft --config cfg.json  (cfg = train() keys + examples_path)"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    with open(cfg["examples_path"], encoding="utf-8") as f:
        examples = [json.loads(l) for l in f if l.strip()]
    summary = train(cfg, examples, log=lambda *x: print(*x, flush=True))
    summary.pop("model", None)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()