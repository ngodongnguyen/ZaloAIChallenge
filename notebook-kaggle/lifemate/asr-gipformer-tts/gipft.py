"""Gipformer 1.5 (Zipformer RNN-T, icefall) fine-tune worker, one variant per GPU: train on train_fit audio (history +
final turns), pick the epoch by dev WER, report final_holdout WER once, then transcribe dev / holdout / public_test with
the chosen epoch (greedy search, as the agent pipeline's sherpa-onnx backend).

    python gipft.py --config cfg.json --variant lr45

lm-A-079 adds speed perturbation (cfg feat_speeds + variant speeds) and per-epoch held-out caches (variant save_epochs).
lm-A-083 adds extra training parts with their own items (variant extra_parts, e.g. TTS audio); in fold mode an extra item
is used only when its `episode` is outside the held-out fold.
Split = the same seed-2026 manifest as lmlib.data.make_manifest (copied verbatim below, as in asrft.py).
Features = kaldi-native-fbank with sherpa-onnx's defaults, precomputed once by the notebook (`python gipft.py --feats`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path


# ------------------------------------------------------------------ split (verbatim from lmlib/data.py)
def audio_paths(row: dict) -> list[str]:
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


def build_items(train_rows: list[dict], public_rows: list[dict]) -> dict:
    """{part: [{audio, text, episode, turn, part}]}; every user audio of an episode goes to the episode's part."""
    m = make_manifest(sorted(train_rows, key=lambda r: r["id"]))
    part_of = {i: p for p, ids in m["ids"].items() for i in ids}
    parts = {"train_fit": [], "dev_seen": [], "dev_unseen": [], "final_holdout": [], "public": []}
    seen = {}
    for r in train_rows:
        turns = [t for t in r.get("history", []) if t.get("role") == "user" and t.get("audio")] + [r]
        for k, t in enumerate(turns):
            turn = "final" if k == len(turns) - 1 else "history"
            if t["audio"] in seen:
                raise ValueError(f"audio shared by two turns: {t['audio']}")
            seen[t["audio"]] = 1
            parts[part_of[r["id"]]].append({"audio": t["audio"], "text": t["audio_text"], "episode": r["id"], "turn": turn,
                                            "part": part_of[r["id"]]})
    for r in public_rows:
        for p in audio_paths(r):
            parts["public"].append({"audio": p, "text": None, "episode": r["id"], "turn": "final" if p == r["audio"] else "history",
                                    "part": "public"})
    return {"manifest_counts": m["counts"], "holdout_apps": m["holdout_apps"], "parts": parts}


# ------------------------------------------------------------------ text: gipformer's vocab is upper-case words, no digits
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


def norm_text(s: str) -> str:
    t = unicodedata.normalize("NFC", s or "").lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def norm_spoken(s: str) -> str:
    return norm_text(verbalize(s))


def target_text(s: str) -> str:
    return norm_spoken(s).upper()


# ------------------------------------------------------------------ metrics (as asrft.py, plus the spoken-form WER)
def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def score(items: list[dict], hyp: dict[str, str]) -> dict:
    """Corpus WER / CER / exact rate, overall and per (part, turn) slice. `wer` compares spoken forms (digits read
    out on both sides: fair to gipformer, which never writes digits); `wer_raw` is asrft.py's metric (digits kept)."""
    def agg(sel):
        we = wn = re_ = rn = ce = cn = ex = 0
        for it in sel:
            g, h = norm_spoken(it["text"]), norm_spoken(hyp.get(it["audio"], ""))
            we += edit_distance(g.split(), h.split()); wn += len(g.split())
            ce += edit_distance(list(g.replace(" ", "")), list(h.replace(" ", ""))); cn += len(g.replace(" ", ""))
            ex += g == h
            gr, hr = norm_text(it["text"]).split(), norm_text(hyp.get(it["audio"], "")).split()
            re_ += edit_distance(gr, hr); rn += len(gr)
        return {"n": len(sel), "wer": we / max(wn, 1), "wer_raw": re_ / max(rn, 1), "cer": ce / max(cn, 1),
                "exact": ex / max(len(sel), 1)}
    out = {"all": agg(items), "final": agg([i for i in items if i["turn"] == "final"])}
    for part in sorted({i["part"] for i in items}):
        out[f"{part}/final"] = agg([i for i in items if i["part"] == part and i["turn"] == "final"])
    return out


# ------------------------------------------------------------------ audio / features
def read_wave(path: Path):
    import numpy as np
    import soundfile as sf

    w, sr = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != 16000:
        import librosa

        w = librosa.resample(w, orig_sr=sr, target_sr=16000)
    return np.ascontiguousarray(w)


def fbank(path: Path, speed: float = 1.0):
    """(T, 80) log-mel, same options as sherpa-onnx's OfflineRecognizer (samples in [-1, 1], no dither).

    speed != 1 is Kaldi-style speed perturbation (tempo and pitch together): resample by 1/speed, read at 16 kHz."""
    import kaldi_native_fbank as knf
    import numpy as np

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20
    opts.mel_opts.high_freq = -400
    fb = knf.OnlineFbank(opts)
    w = read_wave(path)
    if speed != 1.0:
        from fractions import Fraction
        from scipy.signal import resample_poly

        ratio = Fraction(1 / speed).limit_denominator(100)
        w = resample_poly(w, ratio.numerator, ratio.denominator).astype(np.float32)
    fb.accept_waveform(16000, w.tolist())
    fb.input_finished()
    return np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(np.float32)


def _feat_job(args):
    return fbank(Path(args[0]), args[1])


def compute_feats(cfg: dict) -> None:
    """One .npy (concatenated frames) + offsets per split part, under cfg['feat_dir']; run once, workers memory-map."""
    import numpy as np
    from multiprocessing import Pool

    split = json.loads(Path(cfg["split_json"]).read_text(encoding="utf-8"))["parts"]
    fdir = Path(cfg["feat_dir"]); fdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(cfg.get("feat_procs", 4)) as pool:
        jobs = [(part, part, 1.0) for part in split] + [(f"train_fit_sp{s}", "train_fit", s) for s in cfg.get("feat_speeds", [])]
        for part, source, speed in jobs:
            items = split[source]
            root = Path(cfg["public_dir"] if source == "public" else cfg["train_dir"])  # absolute item paths (TTS) override root
            feats = pool.map(_feat_job, [(str(root / it["audio"]), speed) for it in items], chunksize=16)
            np.save(fdir / f"{part}.npy", np.concatenate(feats))
            np.save(fdir / f"{part}.len.npy", np.array([len(f) for f in feats], dtype=np.int64))
            print(f"[feats] {part}: {len(items)} audio, {sum(len(f) for f in feats)} frames, {time.time() - t0:.0f}s", flush=True)


def load_feats(fdir: Path, part: str):
    import numpy as np

    flat = np.load(fdir / f"{part}.npy", mmap_mode="r")
    lens = np.load(fdir / f"{part}.len.npy")
    offs = np.concatenate([[0], np.cumsum(lens)])
    return [flat[offs[i]: offs[i + 1]] for i in range(len(lens))], lens


LOG_EPS = math.log(1e-10)  # lhotse / icefall feature padding value


def make_batches(lens, max_frames: int, rng: random.Random | None = None) -> list[list[int]]:
    """Length-bucketed batches whose padded size (longest x count) stays under max_frames; shuffled when rng is given."""
    key = [n * (rng.uniform(0.9, 1.1) if rng else 1.0) for n in lens]
    batches, cur, longest = [], [], 0
    for i in sorted(range(len(lens)), key=key.__getitem__):
        if cur and max(longest, lens[i]) * (len(cur) + 1) > max_frames:
            batches.append(cur); cur, longest = [], 0
        cur.append(i); longest = max(longest, int(lens[i]))
    if cur:
        batches.append(cur)
    if rng:
        rng.shuffle(batches)
    return batches


def collate(feats, idx, device):
    import numpy as np
    import torch

    lens = [len(feats[i]) for i in idx]
    x = np.full((len(idx), max(lens), 80), LOG_EPS, dtype=np.float32)
    for k, i in enumerate(idx):
        x[k, : lens[k]] = feats[i]
    return torch.from_numpy(x).to(device), torch.tensor(lens, dtype=torch.int64, device=device)


def spec_augment(x, lens, rng: random.Random) -> None:
    """In place, as icefall's get_spec_augment (lhotse SpecAugment, no time warp): 2 freq masks <= 27 bins, time masks
    <= 100 frames covering <= 15% of the utterance; masked with the utterance mean."""
    for b in range(x.size(0)):
        n = int(lens[b])
        mean = x[b, :n].mean()
        for _ in range(2):
            w = rng.randint(0, 27); f0 = rng.randint(0, 80 - w)
            x[b, :n, f0: f0 + w] = mean
        max_tot = 0.15 * n
        k = max(1, min(10, math.ceil(max_tot / 100)))
        for _ in range(k):
            w = rng.randint(0, int(min(100, max_tot // k))); t0 = rng.randint(0, max(0, n - w))
            x[b, t0: t0 + w] = mean


# ------------------------------------------------------------------ model (icefall egs/librispeech/ASR/zipformer)
ZIPFORMER = dict(num_encoder_layers="2,2,3,4,3,2", downsampling_factor="1,2,4,8,4,2",
                 feedforward_dim="512,768,1024,1536,1024,768", num_heads="4,4,4,8,4,4",
                 encoder_dim="192,256,384,512,384,256", query_head_dim="32", value_head_dim="12", pos_head_dim="4",
                 pos_dim=48, encoder_unmasked_dim="192,192,256,256,256,192", cnn_module_kernel="31,31,15,15,15,31",
                 decoder_dim=512, joiner_dim=512, context_size=2, causal=False, chunk_size="16,32,64,-1",
                 left_context_frames="64,128,256,-1")


def build_model(vocab_size: int, blank_id: int):
    """train.py's get_model with its default (= gipformer 1.5) sizes: transducer + CTC head, no attention decoder."""
    from decoder import Decoder
    from joiner import Joiner
    from model import AsrModel
    from scaling import ScheduledFloat
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2

    p = ZIPFORMER
    t = lambda s: tuple(int(x) for x in str(s).split(","))
    embed = Conv2dSubsampling(in_channels=80, out_channels=t(p["encoder_dim"])[0], dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)))
    encoder = Zipformer2(
        output_downsampling_factor=2, downsampling_factor=t(p["downsampling_factor"]), num_encoder_layers=t(p["num_encoder_layers"]),
        encoder_dim=t(p["encoder_dim"]), encoder_unmasked_dim=t(p["encoder_unmasked_dim"]), query_head_dim=t(p["query_head_dim"]),
        pos_head_dim=t(p["pos_head_dim"]), value_head_dim=t(p["value_head_dim"]), pos_dim=p["pos_dim"], num_heads=t(p["num_heads"]),
        feedforward_dim=t(p["feedforward_dim"]), cnn_module_kernel=t(p["cnn_module_kernel"]),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)), warmup_batches=4000.0, causal=p["causal"],
        chunk_size=t(p["chunk_size"]), left_context_frames=t(p["left_context_frames"]))
    enc_dim = max(t(p["encoder_dim"]))
    decoder = Decoder(vocab_size=vocab_size, decoder_dim=p["decoder_dim"], blank_id=blank_id, context_size=p["context_size"])
    joiner = Joiner(encoder_dim=enc_dim, decoder_dim=p["decoder_dim"], joiner_dim=p["joiner_dim"], vocab_size=vocab_size)
    return AsrModel(encoder_embed=embed, encoder=encoder, decoder=decoder, joiner=joiner, attention_decoder=None,
                    encoder_dim=enc_dim, decoder_dim=p["decoder_dim"], vocab_size=vocab_size, use_transducer=True,
                    use_ctc=True, use_attention_decoder=False)


def set_batch_count(model, count: float) -> None:
    for m in model.modules():
        if hasattr(m, "batch_count"):
            m.batch_count = count


def write_cache(path: Path, tag: str, items, hyp):
    """Same layout as lmlib.asr legacy caches (header row, then one record per audio), readable by load_cache."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_header": {"run_hash": tag, "created": time.time()}}) + "\n")
        for it in items:
            f.write(json.dumps({"id": it["audio"], "status": "completed", "text": hyp[it["audio"]]}, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ worker
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant")
    ap.add_argument("--feats", action="store_true", help="precompute features for every split part, then exit")
    ap.add_argument("--smoke", action="store_true", help="load + 2 train steps + decode a few dev audio, then exit")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    if a.feats:
        return compute_feats(cfg)
    v = cfg["variants"][a.variant]
    sys.path[:0] = [cfg["icefall_dir"], str(Path(cfg["icefall_dir"]) / "egs/librispeech/ASR/zipformer")]

    import k2
    import numpy as np
    import sentencepiece as spm
    import torch
    from beam_search import greedy_search_batch, modified_beam_search
    from icefall.utils import create_grad_scaler, get_parameter_groups_with_lrs
    from optim import Eden, ScaledAdam

    device = torch.device("cuda")
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    out = Path(cfg["out_dir"]) / a.variant
    out.mkdir(parents=True, exist_ok=True)
    split = json.loads(Path(cfg["split_json"]).read_text(encoding="utf-8"))["parts"]
    fdir = Path(cfg["feat_dir"])
    dev = split["dev_seen"] + split["dev_unseen"]
    deadline = cfg["session_started"] + cfg["session_budget_s"]
    metrics = {"variant": a.variant, "config": v, "epochs": []}

    def save_metrics():
        (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")

    t = time.time()
    mdir = Path(cfg["model_dir"])
    sp = spm.SentencePieceProcessor(); sp.load(str(mdir / "bpe.model"))
    blank_id, unk_id = sp.piece_to_id("<blk>"), sp.piece_to_id("<unk>")
    model = build_model(sp.get_piece_size(), blank_id)
    state = torch.load(mdir / "model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("model", state), strict=True)
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params + 4022468096 >= 6_000_000_000:
        raise ValueError("LifeMate total parameter limit exceeded")

    fe = {p: load_feats(fdir, p) for p in ("train_fit", "dev_seen", "dev_unseen", "final_holdout", "public")}
    metrics["extra_parts"] = {p: len(split[p]) for p in v.get("extra_parts", [])}
    dev_feats = fe["dev_seen"][0] + fe["dev_unseen"][0]
    dev_lens = np.concatenate([fe["dev_seen"][1], fe["dev_unseen"][1]])
    if "fold" in v:  # lm-A-063: train on the other folds, the held-out fold takes the place of dev
        all_items, (all_feats, all_lens) = split["train_fit"], fe["train_fit"]
        in_fold = [int(hashlib.md5(it["episode"].encode()).hexdigest(), 16) % cfg["n_folds"] == v["fold"] for it in all_items]
        keep, held = [i for i, x in enumerate(in_fold) if not x], [i for i, x in enumerate(in_fold) if x]
        split["train_fit"], fe["train_fit"] = [all_items[i] for i in keep], ([all_feats[i] for i in keep], all_lens[keep])
        dev, dev_feats, dev_lens = [all_items[i] for i in held], [all_feats[i] for i in held], all_lens[held]
    # lm-A-079: speed-perturbed copies of the same training audio (same text), restricted to the same fold
    sources = [(split["train_fit"], *fe["train_fit"])]
    for s in v.get("speeds", []):
        f_s, l_s = load_feats(fdir, f"train_fit_sp{s}")
        if "fold" in v:
            f_s, l_s = [f_s[i] for i in keep], l_s[keep]
        sources.append((split["train_fit"], f_s, l_s))
    # lm-A-083: extra parts (own items and texts); an item whose episode is in the held-out fold is never trained on
    for part in v.get("extra_parts", []):
        items_e, (f_e, l_e) = split[part], load_feats(fdir, part)
        if "fold" in v:
            ok = [i for i, it in enumerate(items_e) if int(hashlib.md5(it["episode"].encode()).hexdigest(), 16) % cfg["n_folds"] != v["fold"]]
            items_e, f_e, l_e = [items_e[i] for i in ok], [f_e[i] for i in ok], l_e[ok]
        sources.append((items_e, f_e, l_e))

    # Train targets: spoken form, upper case; drop audio with <unk> pieces or more tokens than encoder frames (CTC inf)
    tr_items, tr_feats, tr_lens, tr_tok, dropped = [], [], [], [], Counter()
    for it, f, n in ((it, f, n) for items_s, feats_s, lens_s in sources for it, f, n in zip(items_s, feats_s, lens_s)):
        ids = sp.encode(target_text(it["text"]), out_type=int)
        if unk_id in ids:
            dropped["unk"] += 1; continue
        if not ids or ((int(n) - 7) // 2 + 1) // 2 < len(ids):
            dropped["too_short"] += 1; continue
        tr_items.append(it); tr_feats.append(f); tr_lens.append(int(n)); tr_tok.append(ids)
    metrics.update(model_load_s=time.time() - t, parameter_count=n_params, model=cfg["model"], revision=cfg["revision"],
                   n_train=len(tr_items), train_dropped=dict(dropped), n_dev=len(dev))
    print(f"[gipft {a.variant}] loaded {n_params / 1e6:.1f}M params in {metrics['model_load_s']:.0f}s; train {len(tr_items)} audio "
          f"(dropped {dict(dropped)}), dev {len(dev)}", flush=True)

    def decode(feats, lens, method="greedy") -> list[str]:
        model.eval(); res = {}
        order = make_batches(lens, v["eval_max_frames"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for idx in order:
                x, xl = collate(feats, idx, device)
                enc, enc_lens = model.forward_encoder(x, xl)
                if method == "greedy":
                    hyps = greedy_search_batch(model=model, encoder_out=enc, encoder_out_lens=enc_lens)
                else:
                    hyps = modified_beam_search(model=model, encoder_out=enc, encoder_out_lens=enc_lens, beam=4)
                for i, h in zip(idx, hyps):
                    res[i] = sp.decode(h)
        return [res[i] for i in range(len(feats))]

    def eval_dev(epoch, train_s=None, loss=None):
        te = time.time()
        texts = decode(dev_feats, dev_lens)
        hyp = {it["audio"]: s for it, s in zip(dev, texts)}
        rec = {"epoch": epoch, "dev": score(dev, hyp), "s_per_audio": (time.time() - te) / len(dev), "train_s": train_s,
               "train_loss": loss, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20}
        metrics["epochs"].append(rec); save_metrics()
        d = rec["dev"]
        print(f"[gipft {a.variant}] epoch {epoch}: dev WER all {d['all']['wer']:.4f} final {d['final']['wer']:.4f} "
              f"(seen {d['dev_seen/final']['wer']:.4f} unseen {d['dev_unseen/final']['wer']:.4f}; raw final {d['final']['wer_raw']:.4f}) "
              f"{rec['s_per_audio']:.3f}s/audio", flush=True)
        return d["all"]["wer"], hyp

    rng = random.Random(cfg["seed"])
    opt = ScaledAdam(get_parameter_groups_with_lrs(model, lr=v["lr"], include_names=True), lr=v["lr"], clipping_scale=2.0)
    sched = Eden(opt, v.get("lr_batches", 100000.0), v.get("lr_epochs", 100.0), warmup_batches=v.get("warmup_batches", 100.0))
    scaler = create_grad_scaler(enabled=True, init_scale=1.0)
    step = 0

    def train_step(idx) -> tuple[float, int]:
        nonlocal step
        if step % 10 == 0:  # ScheduledFloat (dropout, skip rates) at their end values, as icefall finetune.py
            set_batch_count(model, 100000 + step * v["max_frames"] / 60000)
        step += 1
        x, xl = collate(tr_feats, idx, device)
        spec_augment(x, xl, rng)
        y = k2.RaggedTensor([tr_tok[i] for i in idx])
        with torch.autocast("cuda", dtype=torch.float16):
            simple, pruned, ctc = model(x=x, x_lens=xl, y=y, prune_range=5, am_scale=0.0, lm_scale=0.25)[:3]
            loss = v.get("simple_loss_scale", 0.5) * simple + pruned + v.get("ctc_loss_scale", 0.2) * ctc
        scaler.scale(loss).backward()
        sched.step_batch(step)
        scaler.step(opt); scaler.update(); opt.zero_grad()
        if step % 100 == 0:  # as icefall: the sum-reduced loss starts at scale 1.0, grow it while it is small
            cur = scaler._scale.item()
            if cur < 8.0 or (cur < 32.0 and step % 400 == 0):
                scaler.update(cur * 2.0)
        return loss.item(), int(((xl - 7) // 2 + 1).div(2, rounding_mode="floor").sum())

    if a.smoke:
        model.train()
        for idx in make_batches(tr_lens, v["max_frames"], rng)[:2]:
            print("[smoke] train step loss/frame", (lambda r: r[0] / r[1])(train_step(idx)), flush=True)
        few = list(range(16))
        texts = decode([dev_feats[i] for i in few], dev_lens[few])
        for i, s in zip(few[:5], texts):
            print("[smoke]", dev[i]["text"], "->", s, flush=True)
        print("[smoke] ok, peak MB", torch.cuda.max_memory_allocated() / 2**20, flush=True)
        return

    best_wer, best_hyp = eval_dev(0) if cfg.get("eval_zero_shot", True) else (float("inf"), None)
    best_epoch, best_state = 0, None
    epoch_s = None
    for ep in range(1, v["epochs"] + 1):
        if epoch_s and time.time() + 1.3 * epoch_s + cfg["reserve_s"] > deadline:
            print(f"[gipft {a.variant}] stop before epoch {ep}: session budget", flush=True)
            metrics["stopped_by_budget"] = ep; break
        model.train(); te = time.time(); tot = frames = 0.0
        sched.step_epoch(ep - 1)
        batches = make_batches(tr_lens, v["max_frames"], rng)
        for b, idx in enumerate(batches):
            loss, nf = train_step(idx)
            if not math.isfinite(loss):
                print(f"[gipft {a.variant}] ep {ep} step {b}: loss {loss} (GradScaler skips the step)", flush=True)
                continue
            tot += loss; frames += nf
            if b % 20 == 0:
                print(f"[gipft {a.variant}] ep {ep} step {b}/{len(batches)} loss/frame {tot / max(frames, 1):.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
        wer, hyp = eval_dev(ep, time.time() - te, tot / max(frames, 1))
        if "fold" in v and ep in v.get("save_epochs", ()):  # lm-A-079: held-out transcripts at fixed epochs, chosen before the run
            write_cache(out / f"asr_train_{a.variant}_ep{ep}.shard0.jsonl", f"gipft-oof-{a.variant}-ep{ep}", dev, hyp)
        epoch_s = time.time() - te
        if cfg.get("full_data") or wer < best_wer:  # full_data: dev nằm trong train nên luôn lấy epoch cuối
            best_wer, best_epoch, best_hyp = wer, ep, hyp
            best_state = {k: t.detach().to("cpu", copy=True) for k, t in model.state_dict().items()}

    metrics.update(best_epoch=best_epoch, best_dev_wer=best_wer)
    if best_state is not None:
        model.load_state_dict(best_state)
    elif metrics["epochs"][-1]["epoch"] > 0:  # zero-shot stayed best: back to the released weights
        model.load_state_dict(state.get("model", state))
    if "fold" in v:
        write_cache(out / f"asr_train_{a.variant}.shard0.jsonl", f"gipft-oof-{a.variant}-ep{best_epoch}", dev, best_hyp)
        metrics.update(n_held=len(dev), total_s=time.time() - cfg["session_started"])
        save_metrics()
        print(f"[gipft {a.variant}] done: {len(dev)} held-out audio, WER {best_wer:.4f}", flush=True)
        return
    try:  # beam search on dev for information only (cached transcripts stay greedy, as the agent pipeline decodes)
        texts = decode(dev_feats, dev_lens, "beam")
        metrics["dev_beam4"] = score(dev, {it["audio"]: s for it, s in zip(dev, texts)})
    except Exception as e:  # noqa: BLE001
        metrics["dev_beam4_error"] = f"{type(e).__name__}: {e}"
    hold_items = split["final_holdout"]
    hold = dict(zip([it["audio"] for it in hold_items], decode(*fe["final_holdout"])))
    metrics["holdout"] = score(hold_items, hold)
    tp = time.time()
    pub = dict(zip([it["audio"] for it in split["public"]], decode(*fe["public"])))
    metrics["public_s_per_audio"] = (time.time() - tp) / max(len(pub), 1)
    tag = f"gipft-{'full-' if cfg.get('full_data') else ''}{a.variant}-ep{best_epoch}"
    write_cache(out / f"asr_train_gipft_{a.variant}.shard0.jsonl", tag, dev + hold_items, {**best_hyp, **hold})
    write_cache(out / f"asr_public_test_gipft_{a.variant}.shard0.jsonl", tag, split["public"], pub)
    if cfg.get("full_data"):
        beam = dict(zip([it["audio"] for it in split["public"]], decode(*fe["public"], "beam")))
        write_cache(out / f"asr_public_test_gipft_{a.variant}_beam.shard0.jsonl", tag + "-beam4", split["public"], beam)
    if best_state is not None and cfg.get("save_model", True):
        torch.save({"model": best_state}, out / "model_best.pt")  # icefall format: export-onnx.py can read it
    metrics["total_s"] = time.time() - cfg["session_started"]
    save_metrics()
    h = metrics["holdout"]
    print(f"[gipft {a.variant}] best epoch {best_epoch}: dev WER {best_wer:.4f}; holdout WER all {h['all']['wer']:.4f} "
          f"final {h['final']['wer']:.4f}; public {len(pub)} audio at {metrics['public_s_per_audio']:.3f}s/audio", flush=True)


if __name__ == "__main__":
    main()
