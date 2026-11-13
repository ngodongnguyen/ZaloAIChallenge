"""lm-A-083: new sentences for TTS, built from train text only (no public data).

Each train user turn gets one variant: capitalised spans that do not start a sentence (people, places, brands) are swapped
for other spans of the same length seen in train / synthetic text, and numbers are redrawn with the same shape. Turns of the
269 reviewed synthetic samples (11 public-only apps) are read as they are. The TTS reads the verbalised text, so the label
and the audio say the same words.
"""
from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict

SENT_END = (".", "!", "?", ":", ";", "…")
WORD = re.compile(r"\S+")


def _is_name_token(tok: str) -> bool:
    core = tok.strip("\"'“”‘’()[],.!?;:")
    return bool(core) and core[0].isupper() and not core.isupper() or (len(core) >= 2 and core.isupper() and core.isalpha())


def name_spans(text: str) -> list[tuple[int, int]]:
    """Token index ranges [a, b) of capitalised spans that do not open a sentence."""
    toks = WORD.findall(unicodedata.normalize("NFC", text))
    spans, i = [], 0
    while i < len(toks):
        starts_sentence = i == 0 or toks[i - 1].endswith(SENT_END)
        if _is_name_token(toks[i]) and not starts_sentence and not re.search(r"\d", toks[i]):
            j = i + 1
            while j < len(toks) and _is_name_token(toks[j]) and not toks[j - 1].endswith(SENT_END) and not re.search(r"\d", toks[j]):
                j += 1
            spans.append((i, j)); i = j
        else:
            i += 1
    return spans


def span_pool(texts) -> dict[int, list[str]]:
    pool = defaultdict(set)
    for t in texts:
        toks = WORD.findall(unicodedata.normalize("NFC", t))
        for a, b in name_spans(t):
            words = [w.strip("\"'“”‘’()[],.!?;:") for w in toks[a:b]]
            pool[len(words)].add(" ".join(words))
    return {k: sorted(v) for k, v in pool.items()}


def _new_number(s: str, rng: random.Random) -> str:
    if len(s) >= 5 or (len(s) > 1 and s[0] == "0"):  # phone / code: digit by digit, same length
        return s[0] + "".join(rng.choice("0123456789") for _ in s[1:])
    if len(s) == 1:
        return str(rng.randint(1, 9))
    if len(s) == 2:
        return str(rng.randint(10, 59))
    return str(rng.randint(10 ** (len(s) - 1), 10 ** len(s) - 1))


def variant(text: str, pool: dict[int, list[str]], rng: random.Random, p_name: float = 0.8) -> str:
    text = unicodedata.normalize("NFC", text)
    toks = WORD.findall(text)
    out = list(toks)
    for a, b in reversed(name_spans(text)):
        cands = pool.get(b - a, [])
        if cands and rng.random() < p_name:
            lead = re.match(r"^[\"'“‘(\[]*", toks[a]).group(0)
            tail = re.search(r"[\"'”’)\],.!?;:]*$", toks[b - 1]).group(0)
            out[a:b] = [lead + rng.choice(cands) + tail]
    text = " ".join(out)
    # 100.000 / 1,5 style groups first, then plain digit runs
    return re.sub(r"\d+", lambda m: _new_number(m.group(0), rng), text)


def user_turns(row: dict) -> list[dict]:
    return [t for t in row.get("history", []) if t.get("role") == "user" and t.get("audio_text")] + ([row] if row.get("audio_text") else [])


def build(train_rows, syn_rows, verbalize, seed: int = 2026):
    """[(episode, final audio of that episode, [ {id, text, text_tts, episode, source} ])] grouped by voice reference."""
    rng = random.Random(seed)
    pool = span_pool([t["audio_text"] for r in list(train_rows) + list(syn_rows) for t in user_turns(r)])
    groups = []
    for r in train_rows:
        items = []
        for k, t in enumerate(user_turns(r)):
            text = variant(t["audio_text"], pool, rng)
            items.append({"id": f"tts_{r['id']}_{k}", "text": text, "text_tts": verbalize(text).strip(), "episode": r["id"], "source": "train"})
        groups.append((r["id"], r["audio"], items))
    refs = [(r["id"], r["audio"]) for r in train_rows]
    for r in syn_rows:  # voice of a random train episode; the item follows that episode's fold
        ep, ref = rng.choice(refs)
        items = [{"id": f"tts_{r['id']}_{k}", "text": t["audio_text"], "text_tts": verbalize(t["audio_text"]).strip(), "episode": ep,
                  "source": "synthetic"} for k, t in enumerate(user_turns(r))]
        if items:
            groups.append((ep, ref, items))
    return groups, {k: len(v) for k, v in pool.items()}
