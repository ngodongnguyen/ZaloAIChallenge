"""Hybrid submission that isolates a model's effect on samples touching apps absent from train.

    python loop/make_hybrid.py BASE.jsonl NEW.jsonl OUT.jsonl

A sample is "unseen-app" when BASE or NEW calls a tool whose app is not in the train catalog (decided from the models'
own predictions; no public labels exist or are used). OUT takes NEW on those samples and BASE elsewhere. The LB score is
a per-sample mean, so LB(OUT) - LB(BASE) is NEW's gain on the unseen-app samples alone, and LB(NEW) - LB(OUT) its gain on
the rest (Kiet's lm-B-051 / 062 use the same split).
"""
import json
import sys
from pathlib import Path

TRAIN_CATALOG = Path("C:/Project/zalo_ai/data/LifeMate/train+public_test/train/train_tools_catalog.json")


def load(p):
    lines = [l for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in map(json.loads, lines)}


def main(base_p, new_p, out_p):
    train_apps = {a["id"] for a in json.loads(TRAIN_CATALOG.read_text(encoding="utf-8"))["apps"]}
    base, new = load(base_p), load(new_p)
    assert set(base) == set(new), "submissions cover different ids"
    unseen = lambda r: any(c["name"].split(".")[0] not in train_apps for c in r.get("tool_calls") or [])
    ids = [i for i in base if unseen(base[i]) or unseen(new[i])]
    out = [new[i] if i in set(ids) else base[i] for i in base]
    Path(out_p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    diff = sum(json.dumps(base[i]["tool_calls"], sort_keys=True) != json.dumps(new[i]["tool_calls"], sort_keys=True) for i in ids)
    print(json.dumps({"unseen_app_samples": len(ids), "of": len(base), "changed_there": diff, "out": str(out_p)}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
