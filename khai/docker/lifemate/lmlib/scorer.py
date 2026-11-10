"""Local LifeMate scorer for train/dev: hash gate + call F1 (rulebook formula).

Gold hash = replay label.tool_calls on a scorer-only session (separate from inference). Call matching: same name,
same argument keys; fuzzy (x-match) params match when token-F1 > 0.6 after NFC+lower; other values compare like the
simulator's _eq (strings lower-cased, spaces collapsed). Assumption: optional params present on one side only make the
call unmatched (not confirmed against the organisers' matcher).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter


def _tok(s) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", str(s)).lower())


def token_f1(a, b) -> float:
    ta, tb = _tok(a), _tok(b)
    if not ta and not tb:
        return 1.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def _val_eq(a, b) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return " ".join(a.lower().split()) == " ".join(b.lower().split())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_val_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_val_eq(a[k], b[k]) for k in a)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-9
    return a == b


def call_match(pred: dict, gold: dict, fuzzy: set) -> bool:
    if pred.get("name") != gold.get("name"):
        return False
    pa, ga = pred.get("arguments") or {}, gold.get("arguments") or {}
    if set(pa) != set(ga):
        return False
    for k, gv in ga.items():
        if k in fuzzy:
            if token_f1(pa[k], gv) <= 0.6:
                return False
        elif not _val_eq(pa[k], gv):
            return False
    return True


def count_matches(pred_calls: list, gold_calls: list, fuzzy_of) -> int:
    """Maximum bipartite matching: fuzzy overlaps must not depend on call order."""
    edges=[[j for j,g in enumerate(gold_calls) if call_match(p,g,fuzzy_of(g.get('name')))] for p in pred_calls]
    owner={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen):owner[j]=i;return True
        return False
    return sum(augment(i,set()) for i in range(len(pred_calls)))


def sample_score(pred_calls, pred_hash, gold_calls, gold_hash, fuzzy_of) -> dict:
    hash_ok = pred_hash == gold_hash
    if not gold_calls:
        s = 1.0 if (hash_ok and not pred_calls) else 0.0
        return {"score": s, "hash_ok": hash_ok, "M": 0, "U": len(pred_calls), "G": 0, "tool_f1_before_gate": 1.0 if not pred_calls else 0.0}
    m = count_matches(pred_calls, gold_calls, fuzzy_of)
    u = len(pred_calls) - m
    if not hash_ok or m == 0:
        s = 0.0
    else:
        p, r = m / (m + u), m / len(gold_calls)
        s = 2 * p * r / (p + r)
    return {"score": s, "hash_ok": hash_ok, "M": m, "U": u, "G": len(gold_calls), "tool_f1_before_gate": 2*m/(len(pred_calls)+len(gold_calls))}


def gold_hash(ToolEnv, split: str, sample_id: str, root, gold_calls: list) -> str:
    """Replay the label on a fresh scorer-only session."""
    s = ToolEnv(split, sample_id, root=root)
    for c in gold_calls:
        s.call(c["name"], c.get("arguments") or {})
    return s.get_state_hash()