"""Lane A: transcribe every user audio of a split into a durable cache (one record per audio path), and measure
WER / CER / entity errors on train where audio_text exists.

    python -m lmlib.asr --config cfg.json --shard I      # worker; launch() starts one per GPU
Backends: phowhisper (transformers, fp16 GPU), gipformer (sherpa-onnx RNN-T, CPU), gold (train audio_text; dry-run).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

from .common import DurableJsonl, Deadline, atomic_write_json, config_hash, env_info, read_jsonl_tolerant, set_thread_env, shard_of
from .data import audio_paths, load_rows, resolve_split_dir

RUN_IGNORE = ("shard_index", "num_shards", "out_dir", "resume", "wallclock_s", "input_roots", "split_dir", "limit", "subset_ids")


# ------------------------------------------------------------------ backends
class PhoWhisper:
    def __init__(self, model="vinai/PhoWhisper-medium", revision=None, batch_size=16, **_):
        import torch
        from transformers import pipeline

        self.pipe = pipeline("automatic-speech-recognition", model=model, revision=revision, torch_dtype=torch.float16,
                             device=0 if torch.cuda.is_available() else -1)
        self.batch_size = batch_size
        self.parameter_count = sum(p.numel() for p in self.pipe.model.parameters())

    def transcribe(self, waves: list) -> list[str]:
        inputs = [{"raw": w, "sampling_rate": 16000} for w in waves]
        out = self.pipe(inputs, batch_size=self.batch_size, generate_kwargs={"do_sample": False, "num_beams": 1})
        return [o["text"].strip() for o in out]


class Gipformer:
    def __init__(self, model="g-group-ai-lab/gipformer-68M-rnnt", revision=None, int8=False, num_threads=2, **_):
        import sherpa_onnx
        from huggingface_hub import snapshot_download

        d = Path(snapshot_download(model, revision=revision, allow_patterns=["*.onnx", "tokens.txt", "config.json"]))
        from .common import sha256_file
        sfx = ".int8.onnx" if int8 else ".onnx"
        for name in ["encoder" + sfx, "decoder" + sfx, "joiner" + sfx, "tokens.txt"]:
            if not (d / name).is_file(): raise FileNotFoundError(d / name)
        self.assets = {name: sha256_file(d / name) for name in ["encoder" + sfx, "decoder" + sfx, "joiner" + sfx, "tokens.txt"]}
        for name, sha in _.get('file_hashes', {}).items():
            if name in self.assets and self.assets[name] != sha: raise ValueError(f'ASR weight checksum mismatch: {name}')
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / f"encoder{sfx}"), decoder=str(d / f"decoder{sfx}"), joiner=str(d / f"joiner{sfx}"),
            tokens=str(d / "tokens.txt"), num_threads=num_threads, sample_rate=16000, feature_dim=80, decoding_method="greedy_search")

    def transcribe(self, waves: list) -> list[str]:
        streams = []
        for w in waves:
            s = self.rec.create_stream()
            s.accept_waveform(16000, w)
            streams.append(s)
        self.rec.decode_streams(streams)
        return [s.result.text.strip() for s in streams]


def make_backend(cfg: dict):
    name = cfg.get("backend", "phowhisper")
    if name == "phowhisper":
        return PhoWhisper(**cfg)
    if name == "gipformer":
        return Gipformer(**cfg)
    raise ValueError(f"unknown ASR backend {name}")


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


# ------------------------------------------------------------------ metrics
def norm_text(s: str) -> str:
    t = unicodedata.normalize("NFC", s or "").lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


_NUM_WORDS = {"không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy", "tám", "chín", "mười", "mươi",
              "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "rưỡi", "linh", "lẻ"}
_TIME_WORDS = {"giờ", "phút", "sáng", "trưa", "chiều", "tối", "đêm", "mai", "nay", "mốt", "tuần", "tháng", "thứ", "chủ", "nhật"}


def entity_tokens(gold: str) -> dict[str, list[str]]:
    """Gold tokens that are numbers, time words, or proper names (capitalised, not sentence-initial)."""
    raw = re.findall(r"\w+", unicodedata.normalize("NFC", gold or ""))
    names = [w.lower() for i, w in enumerate(raw) if i > 0 and w[:1].isupper()]
    toks = norm_text(gold).split()
    return {
        "number": [t for t in toks if t.isdigit() or t in _NUM_WORDS],
        "time": [t for t in toks if t in _TIME_WORDS],
        "name": names,
    }


def score_pairs(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (gold, hypothesis): corpus WER/CER and per-entity-class token recall."""
    we = wn = ce = cn = 0
    ent = {k: [0, 0] for k in ("number", "time", "name")}
    for g, h in pairs:
        gt, ht = norm_text(g).split(), norm_text(h).split()
        we += edit_distance(gt, ht)
        wn += len(gt)
        gc, hc = list(norm_text(g).replace(" ", "")), list(norm_text(h).replace(" ", ""))
        ce += edit_distance(gc, hc)
        cn += len(gc)
        hset = set(ht)
        for k, toks in entity_tokens(g).items():
            ent[k][0] += sum(t in hset for t in toks)
            ent[k][1] += len(toks)
    return {
        "n": len(pairs),
        "wer": we / wn if wn else None,
        "word_edits": we, "gold_words": wn,
        "cer": ce / cn if cn else None,
        "char_edits": ce, "gold_chars": cn,
        "entity_recall": {k: (a / b if b else None) for k, (a, b) in ent.items()},
        "entity_counts": {k: b for k, (a, b) in ent.items()},
    }


def gold_texts(rows: list[dict]) -> dict[str, str]:
    out = {}
    for r in rows:
        for t in r.get("history", []):
            if t.get("role") == "user" and t.get("audio") and t.get("audio_text") is not None:
                if t["audio"] in out and out[t["audio"]] != t["audio_text"]: raise ValueError("conflicting gold transcript")
                out[t["audio"]] = t["audio_text"]
        if r.get("audio_text") is not None:
            if r["audio"] in out and out[r["audio"]] != r["audio_text"]: raise ValueError("conflicting gold transcript")
            out[r["audio"]] = r["audio_text"]
    return out


# ------------------------------------------------------------------ worker
def run_hash(cfg: dict) -> str:
    return config_hash(cfg, ignore=RUN_IGNORE)


def cache_name(cfg: dict) -> str:
    return f"asr_{cfg['split']}_{cfg['asr']['backend']}"


def legacy_work(cfg: dict, shard_index: int) -> dict:
    set_thread_env(int(cfg.get("cpu_threads", 1)))
    deadline = Deadline(float(cfg.get("wallclock_s", 3.5 * 3600)))
    split_dir = resolve_split_dir(cfg)
    rows = load_rows(split_dir)
    if cfg.get("subset_ids"):
        keep = set(cfg["subset_ids"])
        rows = [r for r in rows if r["id"] in keep]
    if cfg.get("limit"):
        rows = rows[: int(cfg["limit"])]
    paths = sorted({p for r in rows for p in audio_paths(r)})
    n = int(cfg.get("num_shards", 1))
    mine = [p for p in paths if shard_of(p, n) == shard_index]
    out = Path(cfg["out_dir"])
    cache = DurableJsonl(out / f"{cache_name(cfg)}.shard{shard_index}.jsonl", run_hash(cfg))
    todo = [p for p in mine if p not in cache.done_ids()]
    t0 = time.time()
    backend = None
    gold = gold_texts(rows) if cfg["asr"]["backend"] == "gold" else None
    if gold is None:
        backend = make_backend(cfg["asr"])
    load_s = time.time() - t0
    bs = int(cfg["asr"].get("batch_size", 16))
    audio_s = 0.0
    t_run = time.time()
    stopped = False
    for b in range(0, len(todo), bs):
        if deadline.expired():
            stopped = True
            break
        chunk = todo[b : b + bs]
        try:
            if gold is not None:
                texts, secs = [gold.get(p, "") for p in chunk], [0.0] * len(chunk)
            else:
                waves = [read_wave(split_dir / p) for p in chunk]
                secs = [len(w) / 16000 for w in waves]
                tb = time.time()
                texts = backend.transcribe(waves)
                per = (time.time() - tb) / len(chunk)
            for p, t, s in zip(chunk, texts, secs):
                cache.append({"id": p, "status": "completed", "text": t, "audio_s": round(s, 2), "asr_s": round(per, 3) if gold is None else 0})
                audio_s += s
        except Exception as e:
            for p in chunk:
                cache.append({"id": p, "status": "retryable", "error": f"{type(e).__name__}: {e}"})
        print(f"[asr shard {shard_index}] {b + len(chunk)}/{len(todo)}", flush=True)
    cache.close()
    peak = None
    try:
        import torch

        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    except Exception:
        pass
    summary = {"shard": shard_index, "audios_in_shard": len(mine), "todo": len(todo), "stopped_early_by_wallclock": stopped,
               "model_load_s": round(load_s, 1), "run_s": round(time.time() - t_run, 1), "audio_s": round(audio_s, 1),
               "rtf": round((time.time() - t_run) / max(audio_s, 1e-9), 4), "peak_vram_gb": peak, "env": env_info()}
    atomic_write_json(out / f"{cache_name(cfg)}.summary.shard{shard_index}.json", summary)
    return summary


def load_cache(dirs, split: str | None = None, backend: str | None = None) -> dict[str, str]:
    """{audio relative path: text} from every asr_*.shard*.jsonl under the given dirs (output of this notebook, or
    an attached output version)."""
    texts = {}
    pat = f"asr_{split or '*'}_{backend or '*'}.shard*.jsonl"
    for d in dirs:
        for p in sorted(Path(d).rglob(pat)):
            rows, _ = read_jsonl_tolerant(p)
            for r in rows[1:]:
                if r.get("status") == "completed":
                    texts[r["id"]] = r["text"]
    return texts


def evaluate(cfg: dict) -> dict:
    split_dir = resolve_split_dir(cfg)
    rows = load_rows(split_dir)
    gold = gold_texts(rows)
    hyp = load_cache([cfg["out_dir"]], cfg["split"], cfg["asr"]["backend"])
    pairs = [(gold[p], hyp[p]) for p in sorted(gold) if p in hyp]
    rep = score_pairs(pairs)
    worst = sorted(((edit_distance(norm_text(g).split(), norm_text(h).split()) / max(len(norm_text(g).split()), 1), p, g, h)
                    for p, (g, h) in zip([p for p in sorted(gold) if p in hyp], pairs)), reverse=True)[:30]
    rep["worst"] = [{"audio": p, "wer": round(w, 3), "gold": g, "hyp": h} for w, p, g, h in worst]
    atomic_write_json(Path(cfg["out_dir"]) / f"{cache_name(cfg)}.metrics.json", rep)
    return rep


def launch(cfg_path: str, cfg: dict, gpus: list[int], lib_root: str, module: str = "lmlib.asr", python: str | None = None) -> list[int]:
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    procs = []
    for i in range(int(cfg.get("num_shards", 1))):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus[i % len(gpus)]) if gpus else "", PYTHONUNBUFFERED="1",
                   PYTHONPATH=lib_root + os.pathsep + os.environ.get("PYTHONPATH", ""))
        log = open(out / f"{module.split('.')[-1]}_worker{i}.log", "a", encoding="utf-8")
        procs.append((subprocess.Popen([python or sys.executable, "-m", module, "--config", cfg_path, "--shard", str(i)], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log))
    from .common import wait_workers
    return wait_workers(procs,cfg)



# Strict dev cache contract. Legacy public/SFT caches remain readable only in their legacy presets.
def asr_components(backend):
    from .provenance import source_hash
    from .data import prepare_audio_manifest
    cls = PhoWhisper if backend == 'phowhisper' else Gipformer
    return {'read_wave':source_hash(read_wave), 'backend':source_hash(cls),
            'audio_selection':source_hash(prepare_audio_manifest), 'worker':source_hash(work)}


def asr_cache_key(manifest, backend_cfg, component_hashes):
    from .provenance import digest, RUNTIME_KEYS
    return digest({'audio_manifest_sha256':manifest['audio_manifest_sha256'],
                   'backend_config':{k:v for k,v in backend_cfg.items() if k not in RUNTIME_KEYS},
                   'components':component_hashes, 'preprocess':'mono-float32-16khz-v1'})


def cache_expectation(manifest, backend_cfg, execution=None):
    components=asr_components(backend_cfg['backend'])
    return {'schema':'asr_cache_v1','content_key':asr_cache_key(manifest,backend_cfg,components),
            'audio_manifest_sha256':manifest['audio_manifest_sha256'], 'backend':backend_cfg['backend'],
            'model':backend_cfg['model'],'revision':backend_cfg['revision'],
            'decoding':backend_cfg,'preprocess':'mono-float32-16khz-v1','component_hashes':components,
            'source_execution':execution}


def load_verified_transcripts(cache_dir, expected, audio_ids, allow_partial=False):
    from .provenance import collect_shards
    root=Path(cache_dir);p=root/'cache_manifest.json'
    if not p.is_file():raise ValueError(f'no verified ASR cache manifest: {root}')
    got=json.loads(p.read_text())
    for k in ('schema','content_key','audio_manifest_sha256','backend'):
        if not expected.get(k) or got.get(k)!=expected[k]:raise ValueError(f'ASR cache mismatch: {k}')
    records=collect_shards(root,'transcripts.shard*.jsonl',allowed_ids=audio_ids)
    for f in root.glob('transcripts.shard*.jsonl'):
        rows,_=read_jsonl_tolerant(f);h=rows[0]['_header']
        if h.get('content_key',h.get('run_hash'))!=expected['content_key']:raise ValueError('ASR shard content mismatch')
    texts={i:r['text'] for i,r in records.items() if r.get('status')=='completed' and isinstance(r.get('text'),str)}
    missing=set(audio_ids)-set(texts)
    if missing and not allow_partial:raise ValueError(f'missing ASR audio, including history: {sorted(missing)[:8]}')
    return texts


def work(cfg, shard_index, backend=None):
    if not cfg.get('strict_dev'):return legacy_work(cfg,shard_index)
    from .common import session_deadline, can_start, MemoryMonitor
    from .provenance import digest, freeze_json
    from .data import prepare_audio_manifest
    set_thread_env(int(cfg.get('cpu_threads',1)))
    deadline=session_deadline(cfg);monitor=MemoryMonitor();out=Path(cfg['out_dir'])
    sd=resolve_split_dir(cfg);rows=load_rows(sd)
    manifest=prepare_audio_manifest(rows,cfg['subset_ids'],sd)
    expected=cache_expectation(manifest,cfg['asr'],cfg.get('execution_id'))
    # Source execution is provenance, not a semantic constraint when resuming.
    manifest_path=out/'cache_manifest.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if previous['content_key']!=expected['content_key']:raise ValueError('ASR cache changed')
    else:atomic_write_json(manifest_path,expected)
    freeze_json(out/'audio_manifest.json',manifest)
    n=int(cfg['num_shards']);mine=[p for p in manifest['audio_ids'] if shard_of(p,n)==shard_index]
    rh=digest({'content_key':expected['content_key'],'num_shards':n})
    cache=DurableJsonl(out/f'transcripts.shard{shard_index}.jsonl',rh,expected)
    todo=[p for p in mine if p not in cache.done_ids()]
    start=time.time();loaded_s=0.;audio_s=0.;completed=0;preprocess_s=decode_s=0.;batch_est=float(cfg.get('batch_estimate_s',30))
    try:
        if todo and can_start(deadline,batch_est):
            t=time.time();backend=backend or make_backend(cfg['asr']);loaded_s=time.time()-t
        smoke = None
        if backend is not None and cfg.get('smoke_audio_ids'):
            waves = [read_wave(sd / p) for p in cfg['smoke_audio_ids']]
            single = []
            for wave in waves:
                if not can_start(deadline,batch_est): raise RuntimeError('deadline reached during ASR smoke')
                began = time.time(); result = backend.transcribe([wave]); single.append(time.time()-began)
                if len(result) != 1: raise RuntimeError('ASR batch=1 smoke failed')
            began = time.time(); result = backend.transcribe(waves); batch_s = time.time()-began
            if len(result) != len(waves): raise RuntimeError('ASR batch=16 smoke failed')
            smoke = {'n':len(waves),'batch1_s':single,'batch16_s':batch_s,'metric_used_for_selection':False}
            batch_est = max(batch_est,batch_s*1.5)
        if getattr(backend,'parameter_count',0) + 4022468096 >= 6000000000:
            raise ValueError('LifeMate total parameter limit exceeded')
        for b in range(0,len(todo),int(cfg['asr'].get('batch_size',16))):
            if backend is None or not can_start(deadline,batch_est):break
            chunk=todo[b:b+int(cfg['asr'].get('batch_size',16))];t=time.time()
            try:
                waves=[read_wave(sd/p) for p in chunk];preprocess_s+=time.time()-t;tg=time.time()
                texts=backend.transcribe(waves);elapsed=time.time()-tg;decode_s+=elapsed
                if len(texts)!=len(chunk) or any(not isinstance(t,str) for t in texts):raise ValueError('ASR result cardinality/type mismatch')
                for p,text,w in zip(chunk,texts,waves):
                    duration=len(w)/16000;audio_s+=duration;completed+=1
                    cache.append({'id':p,'status':'completed','text':text,'audio_s':duration,
                                  'batch_decode_s':elapsed,'batch_size':len(chunk),'execution_id':cfg.get('execution_id')})
                batch_est=max(batch_est,(time.time()-t)*1.25)
            except Exception as e:
                for p in chunk:cache.append({'id':p,'status':'retryable','error':f'{type(e).__name__}: {e}'})
        summary={'shard':shard_index,'run_hash':rh,'expected':len(mine),'completed':len(cache.done_ids()),
                 'pending':len(set(mine)-cache.done_ids()),'model_load_s':loaded_s,'preprocess_s':preprocess_s,
                 'decode_s':decode_s,'run_s':time.time()-start,'audio_s':audio_s,
                 's_per_sample':(time.time()-start)/completed if completed else None,
                 'rtf':(time.time()-start)/audio_s if audio_s else None,
                 'throughput_audio_s_per_s':audio_s/(time.time()-start) if completed else None,
                 'peak_vram_mb':monitor.close(),'smoke':smoke,'parameter_count':getattr(backend,'parameter_count',None),'assets':getattr(backend,'assets',None),'execution_id':cfg.get('execution_id')}
        atomic_write_json(out/f'summary.shard{shard_index}.json',summary)
        return summary
    finally:cache.close();monitor.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    print(json.dumps(work(cfg, a.shard), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()