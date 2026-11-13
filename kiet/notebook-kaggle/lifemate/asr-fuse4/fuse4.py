"""lm-A-078: a better span chooser for the Whisper large + Gipformer fusion, chosen by cross-validation on train audio.

Train side: Whisper large dev transcripts (lm-A-043, LoRA on train_fit, greedy) against Gipformer out-of-fold transcripts
(lm-A-063). Folds group every turn of a sample together. Public data is only read to write the final cache.
"""
from __future__ import annotations

import difflib
import hashlib
import math
import random
import unicodedata

import numpy as np

from asr_fuse import DIGITS, SpanModel, TrigramLM, span_features, spoken, spoken_text, _match_case

NUMBER_WORDS = set(DIGITS) | {"mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "linh", "lẻ", "lăm", "mốt", "tư", "rưỡi"}
FILLERS = {"à", "ừ", "ờ", "ạ", "ơi", "nhé", "nha", "nhá", "đi", "thì", "là", "mà", "cái", "đó", "này", "luôn", "giùm", "giúp", "dùm", "với", "hả", "hen", "nghen"}


def plain(word: str) -> str:
    """The word without Vietnamese tone and vowel marks."""
    word = unicodedata.normalize("NFD", word.replace("đ", "d"))
    return "".join(c for c in word if unicodedata.category(c) != "Mn")


def extra_features(lm: TrigramLM, left, a, b, right, position: float) -> list[float]:
    """Features that the logistic chooser of lm-A-060 did not see; values are symmetric or differences a − b."""
    ja, jb = " ".join(a), " ".join(b)
    bigram = lambda w: sum(math.log(1 + lm.bi[(x, y)]) for x, y in zip(w, w[1:])) / max(len(w) - 1, 1)
    edge = lambda w: math.log(1 + lm.bi[(left[-1], w[0])]) + math.log(1 + lm.bi[(w[-1], right[0])]) if w and right else 0.0
    count = lambda w, vocab: sum(x in vocab for x in w)
    return [difflib.SequenceMatcher(None, ja, jb, autojunk=False).ratio(),
            float(bool(a) and bool(b) and [plain(x) for x in a] == [plain(x) for x in b]),
            bigram(a) - bigram(b), edge(a) - edge(b),
            count(a, NUMBER_WORDS) - count(b, NUMBER_WORDS), count(a, FILLERS) - count(b, FILLERS),
            float(len(a)), float(len(b)), position, float(right[:1] == ["</s>"])]


def features(kind: str, lm, left, a, b, right, context, app_words, position) -> list[float]:
    base = span_features(lm, left, a, b, right, context, app_words)
    return base if kind == "base" else base[:-1] + extra_features(lm, left, a, b, right, position) + [1.0]


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def walk(primary: str, secondary: str):
    """Disagreeing spans of the spoken primary against the spoken secondary, in order."""
    a, b = spoken_text(primary), spoken_text(secondary)
    return a, b, difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()


def examples(kind, audios, primary, secondary, gold, lm, context, app_words):
    """One row per span whose choice changes the edit distance to the reference (the oracle path is followed)."""
    X, Y = [], []
    for audio in audios:
        a, b, ops = walk(primary[audio], secondary[audio])
        ref, out, left = gold[audio], [], ["<s>", "<s>"]
        for op, i, j, u, v in ops:
            if op == "equal":
                out += a[i:j]; left += a[i:j]
                continue
            ca, cb = a[i:j], b[u:v]
            right = a[j:j + 2] + (["</s>"] if j + 2 > len(a) else [])
            da, db = edit_distance(ref, out + ca + a[j:]), edit_distance(ref, out + cb + a[j:])
            if da != db:
                X.append(features(kind, lm, left, ca, cb, right, context[audio], app_words[audio], i / max(len(a), 1)))
                Y.append(float(db < da))
            pick = ca if da <= db else cb
            out += pick; left += pick
    return np.array(X), np.array(Y)


def fit_logistic(X, Y, l2=1.0, steps=400):
    mean, scale = X.mean(0), X.std(0) + 1e-6
    mean[-1], scale[-1] = 0.0, 1.0
    Z = (X - mean) / scale
    w = np.zeros(Z.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Z @ w))
        grad = Z.T @ (p - Y) / len(Y) + l2 * w / len(Y)
        hess = (Z * (p * (1 - p))[:, None]).T @ Z / len(Y) + np.eye(len(w)) * (l2 / len(Y) + 1e-6)
        w -= np.linalg.solve(hess, grad)
    return SpanModel(w.tolist(), mean.tolist(), scale.tolist())


class TreeChooser:
    """Gradient boosted trees on the same features; picks the secondary span when p > 0.5."""

    def __init__(self, X, Y, seed=0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                                    l2_regularization=1.0, random_state=seed).fit(X, Y)

    def prefers_secondary(self, f) -> bool:
        return self.model.predict_proba(np.array([f]))[0, 1] > 0.5


def choose(kind, chooser, primary_text, secondary_text, lm, context, app_words) -> list[str]:
    """Spoken words of the fused transcript (for WER only)."""
    a, b, ops = walk(primary_text, secondary_text)
    out, left = [], ["<s>", "<s>"]
    for op, i, j, u, v in ops:
        if op == "equal":
            out += a[i:j]; left += a[i:j]
            continue
        ca, cb = a[i:j], b[u:v]
        right = a[j:j + 2] + (["</s>"] if j + 2 > len(a) else [])
        pick = cb if chooser.prefers_secondary(features(kind, lm, left, ca, cb, right, context, app_words, i / max(len(a), 1))) else ca
        out += pick; left += pick
    return out


def fuse_text(kind, chooser, primary: str, secondary: str, lm, context, app_words) -> str:
    """Same text surgery as asr_fuse.fuse (primary formatting kept), with any chooser and feature set."""
    tokens = primary.split()
    flat, owner = [], []
    for i, token in enumerate(tokens):
        words = spoken(token)
        flat += words; owner += [i] * len(words)
    other = spoken_text(secondary)
    if not flat or not other:
        return primary
    ops = difflib.SequenceMatcher(None, flat, other, autojunk=False).get_opcodes()
    out, left, done = [], ["<s>", "<s>"], 0
    for op, i, j, u, v in ops:
        if op == "equal":
            for t in range(done, owner[j - 1] + 1):
                out.append(tokens[t])
            done = max(done, owner[j - 1] + 1)
            left += flat[i:j]
            continue
        a, b = flat[i:j], other[u:v]
        inside = 0 < i < len(flat) and owner[i - 1] == owner[i] or (a and j < len(flat) and owner[j - 1] == owner[j])
        right = flat[j:j + 2] + (["</s>"] if j + 2 > len(flat) else [])
        keep = not chooser.prefers_secondary(features(kind, lm, left, a, b, right, context, app_words, i / max(len(flat), 1)))
        if inside or keep:
            if a:
                for t in range(done, owner[j - 1] + 1):
                    out.append(tokens[t])
                done = max(done, owner[j - 1] + 1)
            left += a
            continue
        shape = tokens[owner[i]] if a else ""
        if a:
            for t in range(done, owner[i]):
                out.append(tokens[t])
        out += [_match_case(w, shape if k == 0 else "") for k, w in enumerate(b)]
        if a:
            done = max(done, owner[j - 1] + 1)
        left += b
    out += tokens[done:]
    return " ".join(out)


def sample_of(audio: str) -> str:
    return audio.split("/")[1]


def fold_of(audio: str, k: int = 5) -> int:
    return int(hashlib.md5(sample_of(audio).encode()).hexdigest(), 16) % k


def paired_ci(err_a, err_b, items, n=2000, seed=7):
    """WER(a) − WER(b) in points with a bootstrap over samples (all turns of a sample move together)."""
    groups = {}
    for x in items:
        groups.setdefault(sample_of(x), []).append(x)
    keys = sorted(groups)
    def diff(ks):
        xs = [x for k in ks for x in groups[k]]
        n_ref = sum(err_a[x][1] for x in xs)
        return 100 * (sum(err_a[x][0] for x in xs) - sum(err_b[x][0] for x in xs)) / n_ref
    rnd, out = random.Random(seed), []
    for _ in range(n):
        out.append(diff(rnd.choices(keys, k=len(keys))))
    out.sort()
    return round(diff(keys), 3), round(out[int(.025 * n)], 3), round(out[int(.975 * n)], 3)
