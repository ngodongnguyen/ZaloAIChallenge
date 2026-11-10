"""Reads /data/<split>/, writes /result/submission.jsonl (id, tool_calls, state_hash, time in ms per sample).

All hyperparameters are fixed in lifemate/pipeline.py. Prints model load time and predict time to stdout.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lifemate"))
from pipeline import Pipeline, seed_everything  # noqa: E402


def main():
    seed_everything()
    out_dir = Path("/result")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pipe = Pipeline("/data")
    print(f"load model: {time.perf_counter() - t0:.1f} s", flush=True)
    rows = pipe.rows()
    print(f"output will be saved in /result/submission.jsonl ({len(rows)} samples, split {pipe.split})", flush=True)
    t1 = time.perf_counter()
    times = []
    with open(out_dir / "submission.jsonl", "w", encoding="utf-8") as fout, open(out_dir / "trace.jsonl", "w", encoding="utf-8") as ftr:
        for i, row in enumerate(rows, 1):
            r = pipe.run(row)
            times.append(r["time"])
            fout.write(json.dumps({k: r[k] for k in ("id", "tool_calls", "state_hash", "time")}, ensure_ascii=False) + "\n")
            fout.flush()
            ftr.write(json.dumps({"id": r["id"], "time": r["time"], **r["info"]}, ensure_ascii=False) + "\n")
            ftr.flush()
            if i % 20 == 0 or i == len(rows):
                print(f"[{i}/{len(rows)}] last {r['time']} ms, mean {sum(times) / len(times):.0f} ms, max {max(times)} ms", flush=True)
    total = time.perf_counter() - t1
    print(f"predict: {len(rows)} samples, {total * 1000:.0f} ms, mean {total * 1000 / max(len(rows), 1):.0f} ms/sample, "
          f"max {max(times) if times else 0} ms, over 30 s: {sum(t > 30000 for t in times)}", flush=True)


if __name__ == "__main__":
    main()
