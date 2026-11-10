import collections, json
from pathlib import Path
R = Path("C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output/lm_q35_fuse2")
D = Path("C:/Project/zalo_ai/data/LifeMate/train+public_test")
tc = json.load(open(D / "train/train_tools_catalog.json", encoding="utf-8"))
pc = json.load(open(D / "public_test/public_test_tools_catalog.json", encoding="utf-8"))
tkind = {t["name"]: t.get("kind") for a in tc["apps"] for t in a["tools"]}
pkind = {t["name"]: t.get("kind") for a in pc["apps"] for t in a["tools"]}
ptool = {t["name"]: t for a in pc["apps"] for t in a["tools"]}
new_apps = {a["id"] for a in pc["apps"]} - {a["id"] for a in tc["apps"]}

def is_empty(res):
    """ok result whose list-valued fields are all empty (and it has at least one list field)."""
    if not isinstance(res, dict) or res.get("ok") is not True: return False
    lists = [v for k, v in res.items() if isinstance(v, list)]
    return bool(lists) and all(len(v) == 0 for v in lists)

# ---- train gold
rows = [json.loads(l) for l in open(D / "train/train.jsonl", encoding="utf-8")]
n_read = n_empty = 0; nxt = collections.Counter(); by_tool = collections.Counter(); samp = set(); withargs = collections.Counter()
for r in rows:
    calls, res = r["label"]["tool_calls"], r["label"]["tool_results"]
    for i, c in enumerate(calls):
        if tkind.get(c["name"]) != "read": continue
        n_read += 1
        if i < len(res) and is_empty(res[i]):
            n_empty += 1; by_tool[c["name"]] += 1; samp.add(r["id"])
            withargs["with_args" if c.get("arguments") else "no_args"] += 1
            if i + 1 >= len(calls): nxt["END"] += 1
            elif calls[i + 1]["name"] == "sys.ask_missing_info": nxt["ask"] += 1
            else: nxt[tkind.get(calls[i + 1]["name"])] += 1
print(f"TRAIN gold: read calls {n_read}, empty-result {n_empty} ({n_empty / n_read:.1%}) in {len(samp)}/{len(rows)} samples")
print("  next gold step after an empty read:", dict(nxt), "| args:", dict(withargs))
print("  by tool:", by_tool.most_common(12))
ws = sum(1 for r in rows if any(tkind.get(c["name"]) == "write" for c in r["label"]["tool_calls"]))
# ---- public X1 traces
tr = {}
for p in sorted((R / "public").glob("traces.shard*.jsonl")):
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        if "id" in x: tr[x["id"]] = x
G = collections.defaultdict(collections.Counter); tools = collections.Counter(); stuck = []
for qid, t in tr.items():
    calls = [s for s in t["steps"] if s["kind"] == "call"]
    g = "new" if any(c["name"].split(".")[0] in new_apps for c in calls) else "seen"
    c = G[g]; c["n"] += 1
    reads = [x for x in calls if pkind.get(x["name"]) == "read"]
    c["reads"] += len(reads)
    emp = [x for x in reads if is_empty(x["result"])]
    c["empty_reads"] += len(emp)
    if emp:
        c["samples_with_empty"] += 1
        has_write = any(pkind.get(x["name"]) == "write" for x in calls)
        has_ask = any(x["name"] == "sys.ask_missing_info" for x in calls)
        last_read_empty = is_empty(reads[-1]["result"])
        key = "then_write" if has_write else ("then_ask" if has_ask else "ends_read_only")
        c[key] += 1
        if not has_write and not has_ask:
            stuck.append((qid, g, emp[0]["name"], json.dumps(emp[0]["arguments"], ensure_ascii=False)[:70], t["request"][:90]))
        for x in emp: tools[x["name"]] += 1
for g, c in G.items():
    print(f"\nPUBLIC X1 [{g}] n={c['n']}: reads {c['reads']}, empty {c['empty_reads']} ({c['empty_reads'] / max(c['reads'], 1):.1%}); samples with an empty read {c['samples_with_empty']} "
          f"-> ends read-only {c['ends_read_only']}, then ask {c['then_ask']}, then write {c['then_write']}")
print("\nempty reads by tool:", tools.most_common(20))
print(f"\nstuck samples (empty read, no write, no ask): {len(stuck)}")
for s in stuck[:60]: print("  ", s)
print("\nschemas of tools with empty reads:")
for name, _ in tools.most_common(12):
    ps = ptool[name].get("parameters") or {}
    print(f"  {name}: required={ps.get('required', [])} props={list((ps.get('properties') or {}).keys())} | {ptool[name].get('description', '')[:150]}")
