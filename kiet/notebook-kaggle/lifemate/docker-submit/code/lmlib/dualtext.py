"""lm-B-086 / lm-sft-087: one transcript string from two ASR hypotheses, for the agent prompt (train and eval alike).

Whisper (punctuated, digits) stays the main text. When Gipformer (upper case words, no digits) hears other words after both
are put in spoken form, its words are appended as "[ASR 2: ...]" in lower case so the model can pick by context.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()
def _under_1000(n: int, full: bool) -> list[str]:
    h, r = divmod(n, 100)
    t, u = divmod(r, 10)
    out = [DIGITS[h], "trăm"] if h or full else []
    if t == 0:
        if u:
            out += (["linh"] if out else []) + [DIGITS[u]]
    elif t == 1:
        out += ["mười"] + (["lăm" if u == 5 else DIGITS[u]] if u else [])
    else:
        out += [DIGITS[t], "mươi"] + ([{1: "mốt", 5: "lăm"}.get(u, DIGITS[u])] if u else [])
    return out


def number_words(n: int) -> list[str]:
    """123 -> một trăm hai mươi ba; 1005 -> một nghìn không trăm linh năm."""
    if n == 0:
        return ["không"]
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    units = ["", "nghìn", "triệu", "tỷ"]
    if len(groups) > len(units):
        raise ValueError("number too large")
    out = []
    for i in range(len(groups) - 1, -1, -1):
        if groups[i]:
            out += _under_1000(groups[i], full=bool(out)) + ([units[i]] if units[i] else [])
    return out


def verbalize(text: str) -> str:
    """Digits -> spoken words. Phone / ticket numbers (leading 0 or >= 5 digits) and >= 3 digits glued to letters
    (flight RV107) are read digit by digit; other numbers as quantities (RON95 -> RON chín mươi lăm, 8 giờ kém 15)."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\b0\d{2,}(?:[ .]\d{2,})+\b", lambda m: re.sub(r"[ .]", "", m.group(0)), text)  # 0983 214 6755

    def rep(m):
        s, a, b = m.group(0), m.start(), m.end()
        code = (a > 0 and text[a - 1].isalpha()) or (b < len(text) and text[b].isalpha())
        if (code and len(s) >= 3) or (len(s) > 1 and s[0] == "0") or len(s) >= 5:
            words = [DIGITS[int(c)] for c in s]
        else:
            words = number_words(int(s))
        return " " + " ".join(words) + " "

    return re.sub(r"\d+", rep, text)


def spoken(s: str) -> list[str]:
    t = unicodedata.normalize("NFC", verbalize(s)).lower()
    return re.sub(r"[^\w\s]", " ", t).split()


def dual(primary: str, secondary: str | None) -> str:
    primary = (primary or "").strip()
    if not secondary or not secondary.strip() or spoken(primary) == spoken(secondary):
        return primary
    return f"{primary} [ASR 2: {' '.join(spoken(secondary))}]"


def read_cache(path, tag: str | None = None) -> dict[str, str]:
    """{audio: text} from an lmlib ASR cache (header line, then records); tag: required header run_hash prefix."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    head = json.loads(lines[0]).get("_header", {})
    if tag is not None and not str(head.get("run_hash", "")).startswith(tag):
        raise ValueError(f"{path}: run_hash {head.get('run_hash')!r}, cần bắt đầu bằng {tag!r}")
    out = {}
    for l in lines[1:]:
        if l.strip():
            r = json.loads(l)
            if r.get("status") == "completed" and isinstance(r.get("text"), str):
                out[r["id"]] = r["text"]
    return out


def one_file(pattern: str, label: str, root: str = "/kaggle/input") -> Path:
    """Exactly one distinct content for the pattern (the same output may be attached twice)."""
    by_sha = {}
    for p in sorted(Path(root).glob(pattern)):
        if p.is_file():
            by_sha.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), p)
    if len(by_sha) != 1:
        raise FileNotFoundError(f"Cần đúng 1 {label} ({pattern}), tìm thấy {len(by_sha)} bản khác nhau. Kiểm Add Input.")
    return next(iter(by_sha.values()))


def write_cache(path, texts: dict[str, str], tag: str) -> str:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps({"id": a, "status": "completed", "text": t}, ensure_ascii=False) + "\n" for a, t in sorted(texts.items()))
    path.write_text(json.dumps({"_header": {"run_hash": tag}}) + "\n" + body, encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()
