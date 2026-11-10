"""Points lost per failure class (1 - sample score, first failure), with value errors grouped by key type. Train data only."""
import json, sys, collections, re
from pathlib import Path
sys.path.insert(0, "C:/Project/zalo_research"); sys.path.insert(0, "C:/Project/zalo_research/loop")
from error_taxonomy import load, classify
from harness.metric import sample_score
from harness.score import fuzzy_by_tool
from harness.split import DATA_ROOT, load_split, load_train
def ktype(k):
    if re.search(r"(^|_)(date|time|start|end|due|since|until|from|to|deadline|at)$", k): return "date/time"
    if k.endswith("_id") or k in ("id", "phone_number", "account"): return "id/ref"
    if k in ("content", "title", "message", "note", "body", "text", "description", "query", "name", "reason"): return "free-text"
    if k in ("address", "pickup", "dropoff", "destination", "origin", "location", "room", "rooms", "city"): return "place"
    return "other"
labels = {r["id"]: r["label"]["tool_calls"] for r in load_train(DATA_ROOT/"train"/"train.jsonl")}
fz = fuzzy_by_tool(DATA_ROOT/"train"/"train_tools_catalog.json")
for run_path, split_path in zip(sys.argv[1::2], sys.argv[2::2]):
    split = load_split(Path(split_path)); run = load(run_path); ids = [i for i in split["dev"] if i in run]
    mass = collections.Counter(); n = collections.Counter()
    for i in ids:
        r = run[i]; s = sample_score(r["tool_calls"], labels[i], r["state_hash"], split["gold_state_hash"][i], fz)
        c, d = classify(r["tool_calls"], labels[i], r["state_hash"], split["gold_state_hash"][i], fz)
        if c == "wrong_args":
            kind, key = d.split(":", 1); c = f"args {kind} " + (ktype(key) if kind == "value" else key if kind != "value" else "")
            if kind != "value": c = f"args {kind}"
        mass[c] += 1 - s; n[c] += 1
    tot = len(ids)
    print(f"\n== {Path(run_path).stem}  n={tot}  score={1 - sum(mass.values())/tot:.3f}  (points lost per class, % of all samples)")
    for c, m in mass.most_common():
        if c != "ok": print(f"  {c:28s} n={n[c]:3d}  lost={100*m/tot:5.1f}")
