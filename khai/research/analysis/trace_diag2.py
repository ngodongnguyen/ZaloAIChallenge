import collections, json
from pathlib import Path
R = Path("C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output/lm_q35_fuse2")
D = Path("C:/Project/zalo_ai/data/LifeMate/train+public_test")
tc = json.load(open(D / "train/train_tools_catalog.json", encoding="utf-8"))
pc = json.load(open(D / "public_test/public_test_tools_catalog.json", encoding="utf-8"))
tkind = {t["name"]: t.get("kind") for a in tc["apps"] for t in a["tools"]}
kind = {t["name"]: t.get("kind") for a in pc["apps"] for t in a["tools"]}
train_apps = {a["id"] for a in tc["apps"]}
new_apps = {a["id"] for a in pc["apps"]} - train_apps
print("new-app tools by kind:")
for a in pc["apps"]:
    if a["id"] in new_apps:
        print(f"  {a['id']}: " + ", ".join(f"{t['name'].split('.')[1]}[{t['kind'][0]}]" for t in a["tools"]))
# train gold shape
c = collections.Counter()
rows = [json.loads(l) for l in open(D / "train/train.jsonl", encoding="utf-8")]
for r in rows:
    calls = r["label"]["tool_calls"]
    ks = [tkind.get(x["name"]) for x in calls]
    c["n"] += 1
    c["empty"] += not calls
    c["ask"] += any(x["name"] == "sys.ask_missing_info" for x in calls)
    c["read_only"] += bool(calls) and all(k == "read" for k in ks)
    c["has_write"] += "write" in ks
    c["n_calls"] += len(calls)
n = c["n"]
print("\ntrain gold:", {k: round(v / n, 3) for k, v in c.items() if k != "n"}, "n", n)
tr = {}
for p in sorted((R / "public").glob("traces.shard*.jsonl")):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if "id" in r: tr[r["id"]] = r
after = collections.defaultdict(collections.Counter)
ex = collections.defaultdict(list)
for qid, t in tr.items():
    st = t["steps"]
    calls = [s for s in st if s["kind"] == "call"]
    g = "new" if any(s["name"].split(".")[0] in new_apps for s in calls) else "seen"
    for i, s in enumerate(st):
        if s["kind"] != "call" and s.get("guard") in ("nudge_done", "repeat_read"):
            nxt = st[i + 1] if i + 1 < len(st) else None
            if nxt is None:
                what = "END(" + str(t["finished"]) + ")"
            elif nxt["kind"] != "call":
                what = "another_refusal:" + str(nxt.get("guard"))
            elif nxt["name"] == "sys.ask_missing_info":
                what = "ask"
            else:
                what = str(kind.get(nxt["name"]))
            after[(g, s["guard"])][what] += 1
            if len(ex[(g, s["guard"], what)]) < 3:
                ex[(g, s["guard"], what)].append((qid, t["request"][:110], [x["name"] for x in calls], (nxt or {}).get("name"), json.dumps((nxt or {}).get("arguments"), ensure_ascii=False)[:100] if nxt else None))
for k, v in sorted(after.items()):
    print("\nafter", k, dict(v))
for k, v in sorted(ex.items()):
    if k[0] == "new":
        print("\n--", k)
        for e in v: print("   ", e)
