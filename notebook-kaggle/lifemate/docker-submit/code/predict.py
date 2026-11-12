"""LifeMate prediction for team SOH_12A7: /data/<split>/ -> /result/submission.jsonl.

Every hyperparameter is a default in lifemate/pipeline.py (DEFAULTS). One ToolEnv per test case; `time` = ms from
before the case's audio is read until its tool calls and state hash are ready.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.pipeline import DEFAULTS, LifeMatePipeline, find_split, import_tool_env, load_cases, seed_everything

DATA = Path("/data")
RESULT = Path("/result")
OUT_NAME = "submission.jsonl"


def main() -> None:
    seed_everything(DEFAULTS["seed"])
    RESULT.mkdir(parents=True, exist_ok=True)
    split_dir = find_split(DATA)
    ToolEnv = import_tool_env(split_dir)
    cases = load_cases(split_dir)
    print(f"split {split_dir.name}: {len(cases)} test cases", flush=True)

    t = time.perf_counter()
    pipe = LifeMatePipeline(split_dir)
    print(f"load model: {int((time.perf_counter() - t) * 1000)} ms", flush=True)

    out_path = RESULT / OUT_NAME
    debug = open(os.environ["LIFEMATE_TRACE"], "w", encoding="utf-8") if os.environ.get("LIFEMATE_TRACE") else None  # optional check file
    total_ms, slow = 0, 0
    t_all = time.perf_counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, item in enumerate(cases):
            t1 = time.perf_counter()
            env = ToolEnv(split_dir.name, item["id"], root=split_dir.parent)  # exactly one ToolEnv per case
            try:
                trace = pipe.predict(item, env)
            except Exception:  # a broken case keeps whatever its env already holds
                traceback.print_exc()
                trace = {"finished": "error"}
            rec = {"id": item["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
            ms = int((time.perf_counter() - t1) * 1000)
            rec["time"] = ms
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if debug:
                debug.write(json.dumps(dict(trace, id=item["id"], time=ms), ensure_ascii=False) + "\n")
            total_ms += ms
            slow += ms > 30000
            if i % 20 == 0 or ms > 25000:
                print(f"[{i + 1}/{len(cases)}] {item['id']} {ms} ms, {len(rec['tool_calls'])} calls, {trace.get('finished')}", flush=True)
    n = max(len(cases), 1)
    print(f"output saved in {out_path}", flush=True)
    print(f"predict: {len(cases)} mẫu, {int((time.perf_counter() - t_all) * 1000)} ms, trung bình {total_ms / n:.1f} ms/mẫu, "
          f"> 30 s: {slow}", flush=True)


if __name__ == "__main__":
    main()
