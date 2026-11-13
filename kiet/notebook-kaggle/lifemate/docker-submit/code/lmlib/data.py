"""LifeMate split loading, audio lists and the fixed train manifest."""
from __future__ import annotations

import hashlib
import random
import re
from collections import Counter
from pathlib import Path

from .common import find_split_dir, load_jsonl


def resolve_split_dir(cfg: dict) -> Path:
    if cfg.get("split_dir"):
        return Path(cfg["split_dir"])
    split = cfg["split"]
    return find_split_dir(split, cfg.get("input_roots", ["/kaggle/input"]), marker=f"{split}.jsonl")


def load_rows(split_dir: Path) -> list[dict]:
    return load_jsonl(split_dir / f"{split_dir.name}.jsonl")


def audio_paths(row: dict) -> list[str]:
    """Relative paths of every user audio of a sample: history turns first, then the final request."""
    out = [t["audio"] for t in row.get("history", []) if t.get("role") == "user" and t.get("audio")]
    return out + [row["audio"]]


def _template_key(row: dict) -> str:
    text = re.sub(r"\d+", "#", (row.get("audio_text") or "").lower())
    names = ",".join(sorted({c["name"] for c in (row.get("label") or {}).get("tool_calls", [])}))
    return hashlib.md5(f"{names}|{text[:40]}".encode()).hexdigest()


def label_apps(row: dict) -> set[str]:
    calls = list((row.get("label") or {}).get("tool_calls", []))
    for t in row.get("history", []):
        calls += t.get("tool_calls", []) or []
    return {c["name"].split(".", 1)[0] for c in calls if not c["name"].startswith("sys.")}


def make_manifest(rows: list[dict], seed: int = 2026, holdout_apps: int = 4, dev_frac: float = 0.12, final_frac: float = 0.12) -> dict:
    """train_fit / dev_seen / dev_unseen / final_holdout. dev_unseen = samples that use one of `holdout_apps` apps
    (drawn among apps used in 20..120 samples); no train_fit sample uses them. Near-duplicates (same tools + same
    text opening) stay in one part."""
    rng = random.Random(seed)
    use = Counter(a for r in rows for a in label_apps(r))
    cands = sorted(a for a, n in use.items() if 20 <= n <= 120)
    held = sorted(rng.sample(cands, min(holdout_apps, len(cands))))
    unseen = [r["id"] for r in rows if label_apps(r) & set(held)]
    rest = [r for r in rows if r["id"] not in set(unseen)]
    groups: dict[str, list[str]] = {}
    for r in rest:
        groups.setdefault(_template_key(r), []).append(r["id"])
    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(rest)
    ids = {"train_fit": [], "dev_seen": [], "final_holdout": [], "dev_unseen": unseen}
    for k in keys:
        if len(ids["final_holdout"]) < final_frac * n:
            ids["final_holdout"] += groups[k]
        elif len(ids["dev_seen"]) < dev_frac * n:
            ids["dev_seen"] += groups[k]
        else:
            ids["train_fit"] += groups[k]
    return {"seed": seed, "holdout_apps": held, "ids": ids, "counts": {k: len(v) for k, v in ids.items()}}

def prepare_dev_run(cfg: dict, rows: list[dict]) -> dict:
    from .provenance import digest, package_hash
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)): raise ValueError('duplicate episode IDs')
    manifest = make_manifest(sorted(rows, key=lambda r:r['id']), seed=cfg.get('manifest_seed',2026))
    subset=cfg.get('subset','dev_seen')
    selected=sorted(set(subset) if isinstance(subset,list) else
                    (set(ids) if subset=='all' else set().union(*(manifest['ids'][s] for s in subset.split('+')))))
    if not selected:raise ValueError('selected dev manifest is empty')
    if not set(selected)<=set(ids):raise ValueError('unknown episode ID')
    for i,a in enumerate(manifest['ids']):
        for b in list(manifest['ids'])[i+1:]:
            if set(manifest['ids'][a]) & set(manifest['ids'][b]):raise ValueError('overlapping split')
    manifest.update(selected_ids=selected, input_sha256=digest(sorted(rows,key=lambda r:r['id'])),
                    heldout_ids_sha256=digest(manifest['ids']['final_holdout']),
                    code_sha256=package_hash(Path(__file__).parent))
    manifest['manifest_sha256']=digest({'ids':manifest['ids'],'selected_ids':selected,'seed':manifest['seed']})
    return manifest


def prepare_audio_manifest(rows: list[dict], episode_ids: list[str], split_dir=None) -> dict:
    from .provenance import digest
    from .common import sha256_file
    wanted=set(episode_ids);selected={r['id']:r for r in rows if r['id'] in wanted}
    if set(selected)!=wanted:raise ValueError('missing episode ID')
    roles={};gold={};sources={}
    for qid in sorted(selected):
        r=selected[qid]
        turns=[(f'history:{i}',t) for i,t in enumerate(r.get('history',[])) if t.get('role')=='user']+[('final',r)]
        for role,t in turns:
            audio=t.get('audio')
            if not audio:raise ValueError(f'missing user audio: {qid}/{role}')
            roles.setdefault(audio,[]).append({'episode_id':qid,'role':role})
            if t.get('audio_text') is not None:
                if audio in gold and gold[audio]!=t['audio_text']:raise ValueError(f'conflicting gold transcript: {audio}')
                gold[audio]=t['audio_text']
    for audio in sorted(roles):
        if split_dir is None:raise ValueError('split_dir is required to fingerprint audio bytes')
        root=Path(split_dir).resolve();p=(root/audio).resolve()
        if not p.is_relative_to(root) or not p.is_file():raise ValueError(f'missing/unsafe audio: {audio}')
        duration=None
        try:
            import soundfile as sf
            duration=sf.info(p).duration
        except (ImportError, RuntimeError):pass
        sources[audio]={'sha256':sha256_file(p),'bytes':p.stat().st_size,'duration_s':duration}
    payload={'audio_ids':sorted(roles),'episode_roles':roles,'sources':sources}
    payload['audio_manifest_sha256']=digest(payload)
    return payload
