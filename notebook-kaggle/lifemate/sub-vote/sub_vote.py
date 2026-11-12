import json, sys
from collections import Counter
out, files = sys.argv[1], sys.argv[2:]
subs = [{(r := json.loads(l))["id"]: r for l in open(f)} for f in files]
ids = list(subs[0])
key = lambda r: json.dumps(sorted(json.dumps(c, sort_keys=True, ensure_ascii=False) for c in r["tool_calls"]))
rows, changed, wins = [], 0, Counter()
for i in ids:
    ks = [key(s[i]) for s in subs]; c = Counter(ks); top = max(c.values())
    j = next(n for n, k in enumerate(ks) if c[k] == top)
    rows.append(subs[j][i]); changed += j != 0; wins[j] += 1
    assert subs[j][i]["id"] == i
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(out, "rows", len(rows), "changed vs first", changed, "winner index", dict(wins), "unanimous", sum(len(set(key(s[i]) for s in subs)) == 1 for i in ids))
