"""lm-A-083 TTS worker (runs in the VieNeu venv, one process per GPU).

    python tts_worker.py --jobs jobs.jsonl --out DIR --deadline EPOCH

jobs.jsonl: one line per voice group {"ref": wav path, "items": [{"id", "text_tts"}, ...]}; every item of a group is read
in the voice cloned from `ref`. Writes DIR/<id>.wav (16 kHz mono PCM16) and appends DIR/manifest.jsonl; a rerun skips ids
already in the manifest. Stops cleanly at the deadline.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    import torch
    from vieneu import Vieneu

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = out / "manifest.jsonl"
    done = {json.loads(l)["id"] for l in man.read_text(encoding="utf-8").splitlines() if l.strip()} if man.exists() else set()
    jobs = [json.loads(l) for l in Path(a.jobs).read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.smoke:
        jobs = jobs[:2]
    t0 = time.time()
    tts = Vieneu(mode="v3turbo", backend="pytorch", device="cuda")
    print(f"[tts] model loaded in {time.time() - t0:.0f}s, sample rate {tts.sample_rate}, {len(jobs)} voice groups, {len(done)} done", flush=True)
    n_new = audio_s = synth_s = 0.0
    with open(man, "a", encoding="utf-8") as log:
        for g, job in enumerate(jobs):
            if time.time() > a.deadline:
                print(f"[tts] deadline reached after {g} groups", flush=True)
                break
            items = [it for it in job["items"] if it["id"] not in done]
            if not items:
                continue
            ts = time.time()
            try:
                with torch.inference_mode():
                    wavs = tts.infer_batch([it["text_tts"] for it in items], ref_audio=job["ref"], apply_watermark=False)
            except Exception as e:  # noqa: BLE001 - one bad reference must not stop the run
                print(f"[tts] group {g} failed: {type(e).__name__}: {e}", flush=True)
                continue
            synth_s += time.time() - ts
            for it, w in zip(items, wavs):
                w = np.asarray(w, dtype=np.float32).reshape(-1)
                if tts.sample_rate != 16000:
                    w = resample_poly(w, 16000, tts.sample_rate).astype(np.float32)
                dur = len(w) / 16000
                peak = float(np.abs(w).max()) if len(w) else 0.0
                if dur < 0.4 or peak < 1e-3:
                    print(f"[tts] skip {it['id']}: {dur:.2f}s peak {peak:.4f}", flush=True)
                    continue
                if peak > 0.99:
                    w = w * (0.95 / peak)
                path = out / f"{it['id']}.wav"
                sf.write(str(path), w, 16000, subtype="PCM_16")
                log.write(json.dumps({"id": it["id"], "path": str(path), "duration": round(dur, 3), "ref": job["ref"]}, ensure_ascii=False) + "\n")
                log.flush()
                n_new += 1; audio_s += dur
            if g % 20 == 0:
                el = time.time() - t0
                print(f"[tts] group {g}/{len(jobs)}: {int(n_new)} new clips, {audio_s / 60:.1f} min audio, "
                      f"x{audio_s / max(synth_s, 1e-6):.1f} realtime, {el / 60:.1f} min elapsed", flush=True)
    print(f"[tts] done: {int(n_new)} new clips, {audio_s / 60:.1f} min audio, x{audio_s / max(synth_s, 1e-6):.1f} realtime", flush=True)


if __name__ == "__main__":
    main()
