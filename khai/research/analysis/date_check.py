"""Label-free: for model calls with a `date`-like argument, compare the model's date with the date rule 035 parses from the
transcript + current_time. Cross-tab with empty results. Also validate the parser on TRAIN gold (how often it agrees with gold)."""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, "C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output")
import action_normalizer as an
R = Path("C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output/lm_q35_fuse2")
D = Path("C:/Project/zalo_ai/data/LifeMate/train+public_test")
TOOLS = {"flights.search", "train_bus_tickets.search"}
WD = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]

def parse(request, cur):
    now = an._datetime(cur)
    return (an._date(an.text(request), now), now) if now else (None, None)

# ---- train gold: precision of the parser on the same tools
rows = [json.loads(l) for l in open(D / "train/train.jsonl", encoding="utf-8")]
c = collections.Counter(); bad = []
for r in rows:
    for call in r["label"]["tool_calls"]:
        if call["name"] in TOOLS and call["arguments"].get("date"):
            d, now = parse(r["audio_text"], r["context"]["current_time"])
            c["calls"] += 1
            if d is None: c["no_parse"] += 1
            elif str(d) == call["arguments"]["date"]: c["agree"] += 1
            else:
                c["disagree"] += 1
                if len(bad) < 8: bad.append((r["id"], r["context"]["current_time"][:10], WD[now.weekday()], r["audio_text"][:100], call["arguments"]["date"], str(d)))
print("TRAIN gold flights/train search dates vs rule-035 parser:", dict(c))
for b in bad: print("   ", b)
# ---- public traces
prow = {json.loads(l)["id"]: json.loads(l) for l in open(D / "public_test/public_test.jsonl", encoding="utf-8")}
tr = {}
for p in sorted((R / "public").glob("traces.shard*.jsonl")):
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        if "id" in x: tr[x["id"]] = x
tab = collections.Counter(); show = []
for qid, t in tr.items():
    for s in t["steps"]:
        if s["kind"] == "call" and s["name"] in TOOLS and s["arguments"].get("date"):
            d, now = parse(t["request"], prow[qid]["context"]["current_time"])
            res = s["result"]; empty = all(len(v) == 0 for v in res.values() if isinstance(v, list))
            k = "no_parse" if d is None else ("agree" if str(d) == s["arguments"]["date"] else "disagree")
            tab[(k, "empty" if empty else "found")] += 1
            if empty or k == "disagree":
                show.append((qid, prow[qid]["context"]["current_time"][:10], WD[now.weekday()], k, "EMPTY" if empty else "found", s["arguments"], str(d), t["request"][:120]))
print("\nPUBLIC X1 model dates in flights/train search vs parser x result:", {f"{a}/{b}": v for (a, b), v in sorted(tab.items())})
for s in show: print("   ", s)
