"""lm-sft-039: one more epoch on top of lm-sft-021 ep2 (ckpt-000380), dev eval exactly like lm-B-033 whisper_medium.

Inputs are the original outputs (pinned kernel versions in the notebook metadata); every file is checked against the
sha256 recorded when those outputs were downloaded and verified (2026-11-03).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .common import atomic_write_json, atomic_write_text, sha256_file
from .data import audio_paths, load_rows, resolve_split_dir
from .run import select_rows

ADAPTER_SHA = "d0aae0030bce1b662884ab179cdce98067451bec0e0a61bdaf3dc88a9472509e"  # lm-sft-021 ep2 ckpt-000380
WHISPER_TAG = "asrft-medium-ep5"  # lm-A-030 Whisper-medium FT epoch 5, the cache lm-B-033 scored 51.19 with


# (glob under the input roots, sha256) of every file this run reads
INPUTS = {
    "adapter_state": ("**/lm_agent/sft_ep2/ckpt-000380/adapter_state.pt", ADAPTER_SHA),
    "adapter_config": ("**/lm_agent/sft_ep2/ckpt-000380/adapter_config.json", "0047f6e0a39f963898f21d40b9417dd6b81e9ef3b19551e1bff6cd46767d9aef"),
    "complete": ("**/lm_agent/sft_ep2/ckpt-000380/COMPLETE", "b2cf2c9285640fe5aa5f762b8d65775af67207898df4e9d50735ca110a788810"),
    "gip0": ("**/lm_agent/asr_train_gipformer.shard0.jsonl", "6eb8489d6ff3e42858c89618c7d1a3eff6450ece296fecec0c61a1892e0a350d"),
    "gip1": ("**/lm_agent/asr_train_gipformer.shard1.jsonl", "60da5a52466f3a7a3c2f24ebdd40375df1f3f0878373e23319bc9a8be76c8208"),
    "whisper": ("**/asr_ft/medium/asr_train_medium.shard0.jsonl", "1c7d6d2a3139597f7383f061e4986f42e43af662e85b3d64f30310f4c14bf03f"),
    "ref033": ("**/lm_asr_ft_eval/eval_whisper_medium/per_id_scores.jsonl", "06f32fdd0b458899f0d41004ad5bf51cffa5a68b3639f5d949a4147c90b08c90"),
}


def find_inputs(roots) -> dict[str, Path]:
    """Exactly one file with the pinned sha256 per input (other copies, e.g. older versions, are ignored)."""
    out = {}
    for key, (pattern, sha) in INPUTS.items():
        cands = sorted({p.resolve() for r in roots for p in Path(r).glob(pattern) if p.is_file()})
        good = [p for p in cands if sha256_file(p) == sha]
        if len(good) < 1:
            raise FileNotFoundError(f"thiếu input {key} ({pattern}, sha {sha[:12]}): thấy {[str(p) for p in cands]}. Kiểm Add Input.")
        out[key] = good[0]
    return out


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def _whisper_dev(path: Path, needed: list[str]) -> dict[str, str]:
    with path.open(encoding="utf-8") as f:
        header = json.loads(next(f))
        if header.get("_header", {}).get("run_hash") != WHISPER_TAG:
            raise ValueError(f"{path}: run_hash {header} != {WHISPER_TAG}")
        texts = {}
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "completed":
                    texts[r["id"]] = r["text"]
    missing = sorted(set(needed) - texts.keys())
    if missing:
        raise ValueError(f"{path}: thiếu {len(missing)} transcript dev, vd {missing[:3]}")
    return {a: texts[a] for a in needed}


def prepare(config: dict, out: Path) -> dict:
    """Find every input by its pinned sha256, rebuild the checkpoint folder lmlib.sft expects, and write the dev
    Whisper cache the same way lm-B-033 did (header run_hash = source sha256), before any install / model load."""
    src = find_inputs(config["input_roots"])
    ckpt = out / "init_adapter" / "sft_ep2" / "ckpt-000380"
    for key, name in (("adapter_state", "adapter_state.pt"), ("adapter_config", "adapter_config.json"), ("complete", "COMPLETE")):
        _link(src[key], ckpt / name)
    train_cache = out / "asr_train_cache"
    for key in ("gip0", "gip1"):
        _link(src[key], train_cache / src[key].name)

    split_dir = resolve_split_dir(config)
    rows = select_rows(config, load_rows(split_dir))
    ids = sorted(r["id"] for r in rows)
    needed = sorted({a for r in rows for a in audio_paths(r)})
    if len(ids) != config["expected_samples"] or len(needed) != config["expected_audio"]:
        raise ValueError(f"dev {len(ids)} mẫu / {len(needed)} audio, cần {config['expected_samples']} / {config['expected_audio']}")
    whisper_src = src["whisper"]
    texts = _whisper_dev(whisper_src, needed)
    whisper_sha = sha256_file(whisper_src)
    dev_dir = out / "asr_inputs" / "whisper_medium"
    records = [{"_header": {"run_hash": whisper_sha}}] + [{"id": a, "status": "completed", "text": t} for a, t in texts.items()]
    atomic_write_text(dev_dir / "asr_train_whisper_medium.shard0.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    res = {"inputs": {k: str(v) for k, v in src.items()}, "split_dir": str(split_dir), "selected_ids": ids, "n_audio": len(needed),
           "init_adapter": str(ckpt.parent), "train_cache_dir": str(train_cache), "dev_cache_dir": str(dev_dir),
           "whisper_sha256": whisper_sha, "ref033": str(src["ref033"]),
           "empty_dev_transcripts": sum(not t.strip() for t in texts.values())}
    atomic_write_json(out / "input_report.json", res)
    return res


def _scores(path) -> dict[str, float]:
    recs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    table = {r["id"]: r for r in recs}
    if len(table) != len(recs) or any(r.get("pending") for r in recs):
        raise ValueError(f"per-ID scores trùng hoặc chưa xong: {path}")
    return {i: r["score"] for i, r in table.items()}


def paired(a_path, b_path, ids, label: str) -> dict:
    """b − a per id (points), bootstrap CI95 over ids, like lm-B-033."""
    a, b = _scores(a_path), _scores(b_path)
    if set(a) != set(ids) or set(b) != set(ids):
        raise ValueError(f"{label}: tập id khác nhau")
    d = [b[i] - a[i] for i in sorted(ids)]
    rng = random.Random(2026)
    boot = sorted(100 * sum(rng.choices(d, k=len(d))) / len(d) for _ in range(2000))
    return {"compare": label, "n": len(d), "delta_points": round(100 * sum(d) / len(d), 2),
            "ci95": [round(boot[49], 2), round(boot[1949], 2)],
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d), "same": sum(x == 0 for x in d)}
