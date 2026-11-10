import json, sys, collections
from pathlib import Path
sys.path.insert(0, "C:/Project/zalo_research"); sys.path.insert(0, "C:/Project/zalo_research/loop")
from error_taxonomy import load, classify, calls_match
from harness.score import fuzzy_by_tool
from harness.split import DATA_ROOT, load_split, load_train
split = load_split(Path("splits/unseen_apps.json"))
labels = {r["id"]: r["label"]["tool_calls"] for r in load_train(DATA_ROOT/"train"/"train.jsonl")}
fz = fuzzy_by_tool(DATA_ROOT/"train"/"train_tools_catalog.json")
cat = json.load(open(DATA_ROOT/"train"/"train_tools_catalog.json", encoding="utf-8-sig"))
tools = {t["name"]: t for a in cat["apps"] for t in a["tools"]}
run = load(sys.argv[1])
stat = collections.Counter(); ex = []
for i in split["dev"]:
    sub, gold = run[i]["tool_calls"], labels[i]
    used = [False]*len(sub)
    for g in gold:
        hit = next((k for k, c in enumerate(sub) if not used[k] and calls_match(c, g, fz.get(c["name"], set()))), None)
        if hit is not None: used[hit] = True; continue
        same = [c for c in sub if c["name"] == g["name"]]
        if not same: stat["tool_not_called"] += 1; continue
        c = same[0]; ga, sa = g.get("arguments") or {}, c.get("arguments") or {}
        req = set((tools.get(g["name"], {}).get("parameters") or {}).get("required", []))
        for k in sorted(set(ga) | set(sa)):
            if k in ga and k in sa:
                if not calls_match({"name": g["name"], "arguments": {k: sa[k]}}, {"name": g["name"], "arguments": {k: ga[k]}}, fz.get(g["name"], set())):
                    stat["value_" + ("req" if k in req else "opt")] += 1; ex.append((i, g["name"], k, "VAL", ga[k], sa[k]))
            elif k in ga:
                stat["missing_" + ("req" if k in req else "opt")] += 1; ex.append((i, g["name"], k, "MISSING", ga[k], None))
            else:
                stat["extra_" + ("req" if k in req else "opt")] += 1; ex.append((i, g["name"], k, "EXTRA", None, sa[k]))
print(stat)
for e in ex[:60]: print(json.dumps(e, ensure_ascii=False)[:230])
# --- split errors by held-out app vs seen app
allrows = load_train(DATA_ROOT/"train"/"train.jsonl")
ev = set(split["dev"]) | set(split.get("holdout", []))
seen_apps = {c["name"].split(".")[0] for r in allrows if r["id"] not in ev for c in r["label"]["tool_calls"]}
held = {c["name"].split(".")[0] for i in split["dev"] for c in labels[i]} - seen_apps
print("held-out apps:", held)
by = collections.Counter(); tot = collections.Counter()
for i in split["dev"]:
    sub, gold = run[i]["tool_calls"], labels[i]
    used = [False]*len(sub)
    for g in gold:
        h = "HELD" if g["name"].split(".")[0] in held else "seen"
        tot[h] += 1
        hit = next((k for k, c in enumerate(sub) if not used[k] and calls_match(c, g, fz.get(c["name"], set()))), None)
        if hit is not None: used[hit] = True; continue
        by[(h, "tool_not_called" if not any(c["name"] == g["name"] for c in sub) else "args")] += 1
print("gold calls:", tot, "unmatched:", by)
