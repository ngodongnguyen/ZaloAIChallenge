"""lm-A-049: same Whisper-medium FT weights (lm-A-030), other decoders: beam search and a context prompt.

    python -m lmlib.whisper_decode --config cfg.json --variants greedy,beam5 --shard 0 --num-shards 1

Prompts hold only what the agent has at run time: profile, assistant turns, tool results and the greedy transcript of
earlier user turns. Never audio_text.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from .asr import edit_distance, norm_text, read_wave
from .common import atomic_write_json

VARIANTS = {"greedy": {"num_beams": 1, "prompt": False, "bs": 16},
            "beam5": {"num_beams": 5, "prompt": False, "bs": 8},
            "prompt": {"num_beams": 1, "prompt": True, "bs": 1},
            "beam5_prompt": {"num_beams": 5, "prompt": True, "bs": 1}}
MAX_NEW_TOKENS = 160
PROMPT_TOKENS = 180  # Whisper decoder holds 448 positions: prompt + 4 start tokens + MAX_NEW_TOKENS must fit
NOT_A_NAME = re.compile(r"^[a-z]+(_[\w-]+)+$|^\d{4}-\d{2}-\d{2}|^(true|false|ok|VND.*)$|^https?:")


def _names(x, out: list[str]) -> list[str]:
    """Text values of tool results (contact names, event titles...), in order, once each. IDs and dates carry no spoken words."""
    if isinstance(x, dict):
        for v in x.values():
            _names(v, out)
    elif isinstance(x, list):
        for v in x:
            _names(v, out)
    elif isinstance(x, str) and 2 <= len(x) <= 60 and not NOT_A_NAME.match(x) and x not in out:
        out.append(x)
    return out


def context_prompt(row: dict, audio: str, earlier: dict[str, str]) -> str:
    """The conversation before `audio`; the end of the prompt weighs most, so the last turn goes last."""
    names, talk = [], []
    for t in row.get("history", []):
        if t.get("audio") == audio:
            break
        if t.get("role") == "user":
            talk.append(earlier.get(t.get("audio"), ""))
        else:
            talk.append(t.get("text") or "")
            _names(t.get("tool_results"), names)
    profile = (row.get("context") or {}).get("user_profile") or {}
    head = [profile["name"]] if profile.get("name") else []
    return ". ".join(s.strip() for s in head + names + talk if s and s.strip())


def prompt_ids(tok, text: str, limit: int = PROMPT_TOKENS):
    import torch

    if not text.strip():
        return None
    ids = tok.get_prompt_ids(text, return_tensors="pt")
    return ids if len(ids) <= limit + 1 else torch.cat([ids[:1], ids[-limit:]])


def strip_to_answer(seq, sot: int):
    """generate() may keep the prompt in front: the answer starts after the last start-of-transcript token."""
    hits = (seq == sot).nonzero()
    return seq[int(hits[-1]) + 1:] if len(hits) else seq


def decode_items(model, tok, fe, items: list[dict], root: Path, variant: str, device: str) -> dict[str, str]:
    import torch

    v = VARIANTS[variant]
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    out = {}
    for b in range(0, len(items), v["bs"]):
        chunk = items[b : b + v["bs"]]
        feats = fe([read_wave(root / it["audio"]) for it in chunk], sampling_rate=16000, return_tensors="pt").input_features.to(device)
        kw = {}
        if v["prompt"]:
            ids = prompt_ids(tok, chunk[0]["prompt"])
            if ids is not None:
                kw["prompt_ids"] = ids.to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            seqs = model.generate(input_features=feats, language="vi", task="transcribe", max_new_tokens=MAX_NEW_TOKENS,
                                  num_beams=v["num_beams"], do_sample=False, use_cache=True, **kw)
        for it, seq in zip(chunk, seqs):
            out[it["audio"]] = tok.decode(strip_to_answer(seq, sot), skip_special_tokens=True).strip()
    return out


def word_stats(gold: dict[str, str], hyp: dict[str, str]) -> dict[str, tuple[int, int]]:
    """{audio: (word edits, gold words)}, same normalisation as the lm-A-030 WER."""
    out = {}
    for a, g in gold.items():
        g, h = norm_text(g).split(), norm_text(hyp[a]).split()
        out[a] = (edit_distance(g, h), len(g))
    return out


def wer(stats: dict[str, tuple[int, int]], audios=None) -> float:
    sel = [stats[a] for a in (audios if audios is not None else stats)]
    return sum(s[0] for s in sel) / max(sum(s[1] for s in sel), 1)


def gain_ci(base: dict, other: dict, n: int = 2000) -> dict:
    """WER(base) − WER(other) in percentage points, bootstrap CI95 over audio."""
    keys = sorted(base)
    rng = random.Random(2026)
    boot = []
    for _ in range(n):
        pick = rng.choices(keys, k=len(keys))
        boot.append(100 * (wer(base, pick) - wer(other, pick)))
    boot.sort()
    return {"gain_points": round(100 * (wer(base) - wer(other)), 3), "ci95": [round(boot[int(.025 * n)], 3), round(boot[int(.975 * n) - 1], 3)]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = WhisperProcessor.from_pretrained(cfg["model"])
    tok, fe = proc.tokenizer, proc.feature_extractor
    tok.set_prefix_tokens(language="vietnamese", task="transcribe", predict_timestamps=False)
    # float32 + autocast reproduces the lm-A-030 cache; float16 reproduces lm-A-034
    model = WhisperForConditionalGeneration.from_pretrained(cfg["model"], torch_dtype=getattr(torch, cfg.get("dtype", "float32"))).to(device).eval()
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    items = json.loads(Path(cfg["items_json"]).read_text(encoding="utf-8"))[a.shard :: a.num_shards]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for variant in a.variants.split(","):
        t0 = time.time()
        hyp = decode_items(model, tok, fe, items, Path(cfg["split_dir"]), variant, device)
        rec = {"variant": variant, "n": len(items), "s_per_audio": (time.time() - t0) / max(len(items), 1), "hyp": hyp,
               "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None}
        atomic_write_json(out / f"{variant}.shard{a.shard}.json", rec)
        print(f"[whisper_decode] {variant}: {len(items)} audio, {rec['s_per_audio']:.3f} s/audio, peak {rec['peak_vram_mb']}", flush=True)


if __name__ == "__main__":
    main()
