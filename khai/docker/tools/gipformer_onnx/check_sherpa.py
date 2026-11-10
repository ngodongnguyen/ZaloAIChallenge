"""Compare sherpa-onnx modified_beam_search (4 paths) on the exported ONNX with k101's icefall beam-4 cache (public_test)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
cache = {}
for line in Path("/w/ref/asr_public_test_gipft_lr15_beam.shard0.jsonl").read_text(encoding="utf-8").splitlines()[1:]:
    r = json.loads(line)
    cache[r["id"]] = r["text"]
rec = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder="/w/onnx/encoder.onnx", decoder="/w/onnx/decoder.onnx", joiner="/w/onnx/joiner.onnx", tokens="/w/base/tokens.txt",
    num_threads=8, sample_rate=16000, feature_dim=80, decoding_method="modified_beam_search", max_active_paths=4)
keys = sorted(cache)[:N]
same = 0
diffs = []
t0 = time.time()
for k in keys:
    wav, sr = sf.read(f"/data/public_test/{k}", dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    s = rec.create_stream()
    s.accept_waveform(16000, np.ascontiguousarray(wav))
    rec.decode_stream(s)
    hyp = s.result.text
    ok = hyp.strip().lower() == cache[k].strip().lower()
    same += ok
    if not ok and len(diffs) < 8:
        diffs.append((k, cache[k], hyp))
print(f"{same}/{len(keys)} identical (case-insensitive), {(time.time() - t0) / len(keys):.2f} s/audio")
for d in diffs:
    print(" ", d)
