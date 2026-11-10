"""Retrieved few-shot examples: for each request, the k most similar train samples (gold transcript + gold tool calls
with short results) go into the prompt, so the model sees the dataset's conventions (read before write, when to ask,
argument formats) for similar requests.

Pool: train_fit only when evaluating on the train split (dev samples never see their own labels or dev labels);
every train sample when running public/private. Similarity = cosine over word 1-2 gram TF-IDF of the request, plus a
bonus when the example's apps are installed in the target sample. Examples with the same tool sequence are skipped so
the k shots are diverse.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter


def _tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFC", (text or "").lower())
    w = re.findall(r"\w+", t)
    return w + [f"{a}_{b}" for a, b in zip(w, w[1:])]


def _short(v, n: int) -> str:
    s = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return s if len(s) <= n else s[: n - 1] + "…"


def _apps(calls: list[dict]) -> set[str]:
    return {c["name"].split(".", 1)[0] for c in calls if not c["name"].startswith("sys.")}


class FewShot:
    def __init__(self, rows: list[dict], k: int = 3, result_chars: int = 200, history_chars: int = 300, app_bonus: float = 0.15):
        self.k, self.result_chars, self.history_chars, self.app_bonus = k, result_chars, history_chars, app_bonus
        self.rows = [r for r in rows if r.get("label") is not None and r.get("audio_text")]
        df = Counter()
        tfs = []
        for r in self.rows:
            tf = Counter(_tokens(r["audio_text"]))
            tfs.append(tf)
            df.update(tf.keys())
        n = len(self.rows)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.vecs = [self._vec(tf) for tf in tfs]
        self.apps = [_apps(r["label"]["tool_calls"]) for r in self.rows]
        self.seqs = [tuple(c["name"] for c in r["label"]["tool_calls"]) for r in self.rows]
        self.ids = [r["id"] for r in self.rows]

    def _vec(self, tf: Counter) -> dict:
        v = {t: c * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def select(self, text: str, installed: set[str], exclude_id: str | None = None) -> list[dict]:
        q = self._vec(Counter(_tokens(text)))
        scored = []
        for i, v in enumerate(self.vecs):
            if self.ids[i] == exclude_id:
                continue
            sim = sum(x * v.get(t, 0.0) for t, x in q.items())
            apps = self.apps[i]
            if apps:
                sim += self.app_bonus * len(apps & installed) / len(apps)
            scored.append((sim, i))
        scored.sort(key=lambda s: (-s[0], self.ids[s[1]]))
        out, seen = [], set()
        for _, i in scored:
            if self.seqs[i] in seen:
                continue
            seen.add(self.seqs[i])
            out.append(self.rows[i])
            if len(out) >= self.k:
                break
        return out

    def render_one(self, r: dict) -> str:
        lines = []
        hist = r.get("history") or []
        if hist:
            last_user = next((t for t in reversed(hist) if t.get("role") == "user"), None)
            last_bot = next((t for t in reversed(hist) if t.get("role") != "user"), None)
            ctx = []
            if last_user:
                ctx.append(f"Người dùng: {last_user.get('audio_text') or ''}")
            if last_bot:
                ctx.append(f"Trợ lý: {last_bot.get('text', '')}")
            lines.append("Lượt trước: " + " / ".join(ctx)[: self.history_chars])
        lines.append(f"Yêu cầu: {r['audio_text']}")
        calls = r["label"]["tool_calls"]
        results = (r["label"].get("tool_results") or []) + [None] * len(calls)
        if not calls:
            lines.append('1. {"done": true}  (không gọi tool nào)')
        for j, (c, res) in enumerate(zip(calls, results), 1):
            line = f"{j}. {_short({'name': c['name'], 'arguments': c['arguments']}, 400)}"
            if res is not None and not c["name"].startswith("sys."):
                line += f"\n   kết quả {_short(res, self.result_chars)}"
            lines.append(line)
        if calls and calls[-1]["name"] != "sys.ask_missing_info":
            lines.append(f'{len(calls) + 1}. {{"done": true}}')
        return "\n".join(lines)

    def render(self, text: str, installed: set[str], exclude_id: str | None = None) -> str:
        if self.k <= 0 or not self.rows:
            return ""
        shots = self.select(text, installed, exclude_id)
        return "\n\n".join(f"## Ví dụ {i}\n{self.render_one(r)}" for i, r in enumerate(shots, 1))


def pool_rows(cfg: dict, split_dir, load_rows, make_manifest) -> list[dict]:
    """Train rows allowed as examples for this run (see module doc)."""
    from pathlib import Path

    split_dir = Path(split_dir)
    if split_dir.name == "train":
        rows = load_rows(split_dir)
        fit = set(make_manifest(rows, seed=cfg.get("manifest_seed", 2026))["ids"]["train_fit"])
        return [r for r in rows if r["id"] in fit]
    train_dir = Path((cfg.get("fewshot") or {}).get("train_dir") or split_dir.parent / "train")
    if not (train_dir / "train.jsonl").exists():
        raise FileNotFoundError(f"few-shot pool needs train.jsonl in {train_dir}; set fewshot.train_dir or fewshot.k=0")
    return load_rows(train_dir)
