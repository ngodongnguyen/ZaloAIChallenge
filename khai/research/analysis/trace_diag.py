"""Label-free diagnostics of the X1 public run (k015): how episodes end and what goes wrong, split by whether the sample's
model calls touch an app that exists only in the public catalog. No labels, no scores: only the agent's own traces."""
import collections
import json
from pathlib import Path

R = Path("C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output/lm_q35_fuse2")
D = Path("C:/Project/zalo_ai/data/LifeMate/train+public_test")
train_apps = {a["id"] for a in json.load(open(D / "train/train_tools_catalog.json", encoding="utf-8"))["apps"]}
pub_cat = json.load(open(D / "public_test/public_test_tools_catalog.json", encoding="utf-8"))
kind = {t["name"]: t.get("kind") for a in pub_cat["apps"] for t in a["tools"]}
new_apps = {a["id"] for a in pub_cat["apps"]} - train_apps
rows = {json.loads(l)["id"]: json.loads(l) for l in open(D / "public_test/public_test.jsonl", encoding="utf-8")}
tr = {}
for p in sorted((R / "public").glob("traces.shard*.jsonl")):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if "id" in r:
            tr[r["id"]] = r
print("traces", len(tr), "new apps", sorted(new_apps))


def app(n):
    return n.split(".")[0]


G = collections.defaultdict(lambda: collections.Counter())
ex = collections.defaultdict(list)
for qid, t in tr.items():
    calls = [s for s in t["steps"] if s["kind"] == "call"]
    inv = [s for s in t["steps"] if s["kind"] != "call"]
    installed_new = set(rows[qid]["context"].get("installed_apps", {})) & new_apps
    g = "calls_new_app" if any(app(c["name"]) in new_apps for c in calls) else ("new_installed_not_called" if installed_new else "no_new_app")
    c = G[g]
    c["n"] += 1
    c["fin_" + str(t["finished"])] += 1
    c["n_calls"] += len(calls)
    c["calls>=3"] += len(calls) >= 3
    c["no_call"] += not calls
    c["ask"] += any(x["name"] == "sys.ask_missing_info" for x in calls)
    c["has_write"] += any(kind.get(x["name"]) == "write" for x in calls)
    c["read_only"] += bool(calls) and all(kind.get(x["name"]) == "read" for x in calls)
    bad = [x for x in calls if isinstance(x.get("result"), dict) and x["result"].get("ok") is False]
    c["tool_error_samples"] += bool(bad)
    c["tool_errors"] += len(bad)
    c["invalid_samples"] += bool(inv)
    for s in inv:
        c["inv_" + str(s.get("guard") or "schema")] += 1
    for x in bad:
        ex[g].append((qid, x["name"], json.dumps(x["arguments"], ensure_ascii=False)[:90], str(x["result"].get("error"))[:110]))
    for s in inv:
        if not s.get("guard"):
            ex[g + ":schema"].append((qid, json.dumps(s.get("proposal"), ensure_ascii=False)[:110], str(s.get("error"))[:110]))
keys = ["n", "n_calls", "calls>=3", "no_call", "ask", "has_write", "read_only", "tool_error_samples", "tool_errors", "invalid_samples"]
for g, c in G.items():
    n = c["n"]
    print(f"\n== {g}: n={n}")
    print("  " + ", ".join(f"{k}={c[k] / n:.2f}" if k != "n" else f"n={n}" for k in keys))
    print("  finished:", {k[4:]: f"{v / n:.1%}" for k, v in sorted(c.items()) if k.startswith("fin_")})
    print("  invalid proposals by guard:", {k[4:]: v for k, v in sorted(c.items()) if k.startswith("inv_")})
for g in ex:
    print(f"\n-- examples {g} ({len(ex[g])})")
    cnt = collections.Counter(e[1] if ":" not in g else e[2][:60] for e in ex[g])
    print("  top:", cnt.most_common(8))
    for e in ex[g][:6]:
        print("  ", e)
