"""CPU checks of loop/searchfix.py.
  train : every gold call sequence goes through the wrapper -> how often a rule fires on correct behaviour (false positives),
          and whether the logged calls / state hash still equal the plain run.
  public: the calls X1 made in the k015 run go through the wrapper -> how often each rule fires and what it finds."""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, "C:/Project/zalo_research/loop")
import searchfix as sf
D = Path("C:/Project/zalo_ai/data/LifeMate/train+public_test")
split = sys.argv[1]
sys.path.insert(0, str(D / split))
from zaic_tools import ToolEnv
cat = json.load(open(D / split / f"{split}_tools_catalog.json", encoding="utf-8"))
tools = {t["name"]: t for a in cat["apps"] for t in a["tools"]}
print("trip-search tools:", [n for n, t in tools.items() if sf.is_trip_search(t)], "| optional-query tools:", [n for n, t in tools.items() if sf.has_optional_query(t)])
rows = [json.loads(l) for l in open(D / split / f"{split}.jsonl", encoding="utf-8")]
ev = collections.Counter(); samples = collections.defaultdict(set); changed = 0; n = 0; shown = collections.Counter()
if split == "train":
    seqs = {r["id"]: (r["audio_text"], r["label"]["tool_calls"]) for r in rows}
else:
    R = Path("C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output/lm_q35_fuse2/public")
    seqs = {}
    for p in sorted(R.glob("traces.shard*.jsonl")):
        for l in open(p, encoding="utf-8"):
            t = json.loads(l)
            if "id" in t: seqs[t["id"]] = (t["request"], [{"name": s["name"], "arguments": s["arguments"]} for s in t["steps"] if s["kind"] == "call"])
by = {r["id"]: r for r in rows}
for qid, (request, calls) in seqs.items():
    n += 1
    plain = ToolEnv(split, qid, root=D)
    for c in calls: plain.call(c["name"], json.loads(json.dumps(c["arguments"])))
    env = ToolEnv(split, qid, root=D)
    w = sf.SearchFixEnv(env, by[qid], request, tools)
    for c in calls:
        a = json.loads(json.dumps(c["arguments"]))
        if w.validate(c["name"], a).get("ok"): w.call(c["name"], a)
    if w.get_tool_calls() != plain.get_tool_calls() or w.get_state_hash() != plain.get_state_hash(): changed += 1
    for e in w.events:
        k = (e["rule"], e.get("name"), e.get("outcome")); ev[k] += 1; samples[k].add(qid)
        if shown[k] < 3:
            shown[k] += 1; print("   ", qid, by[qid]["context"]["current_time"][:10], e, "|", request[:90])
print(f"\n{split}: {n} samples, wrapper changed the logged calls in {changed}")
for k, v in sorted(ev.items(), key=lambda x: -x[1]): print(f"  {k}: {v} events in {len(samples[k])} samples")
print("  samples with any rule:", len(set().union(*samples.values())) if samples else 0)
