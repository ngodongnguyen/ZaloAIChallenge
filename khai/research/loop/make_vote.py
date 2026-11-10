"""Per-sample majority vote over whole predictions (tool_calls compared canonically); ties -> the earlier file.
python loop/make_vote.py OUT IN1 IN2 ...   (IN1 = best model, wins ties)"""
import json, sys
from collections import Counter
out, ins = sys.argv[1], sys.argv[2:]
runs = [{(r := json.loads(l))["id"]: r for l in open(p, encoding="utf-8")} for p in ins]
key = lambda r: json.dumps(r["tool_calls"], sort_keys=True, ensure_ascii=False)
taken, unanimous, rows = Counter(), 0, []
for i in runs[0]:
    ks = [key(m[i]) for m in runs]
    c = Counter(ks); best = max(c.values())
    j = next(n for n, k in enumerate(ks) if c[k] == best)
    unanimous += best == len(runs); taken[j] += 1; rows.append(runs[j][i])
with open(out, "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"n": len(rows), "unanimous": unanimous, "taken_from": {ins[j].split("_", 1)[-1]: n for j, n in sorted(taken.items())}, "out": out}))
