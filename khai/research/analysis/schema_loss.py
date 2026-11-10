import json, sys, collections
def walk(split):
    cat = json.load(open(f"{split}/{split}_tools_catalog.json", encoding="utf-8"))
    tools = {t["name"]: t for a in cat["apps"] for t in a["tools"]}
    n = long = nested = 0; ex_long = []; ex_nest = []; tool_desc_long = 0
    longp, nestp = set(), set()
    for name, t in tools.items():
        for k, p in ((t.get("parameters") or {}).get("properties") or {}).items():
            n += 1
            d = p.get("description") or ""
            if len(d) > 80:
                long += 1; longp.add((name, k)); ex_long.append((name, k, d))
            it = p.get("items") or {}
            if (p.get("type") == "object" and p.get("properties")) or (it.get("type") == "object" and it.get("properties")) or p.get("type") == "object":
                nested += 1; nestp.add((name, k)); ex_nest.append((name, k, json.dumps(p, ensure_ascii=False)[:300]))
    print(f"== {split}: tools {len(tools)}, params {n}, desc>80 {long}, object/nested {nested}")
    return tools, longp, nestp, ex_long, ex_nest
tr = walk("train"); pt = walk("public_test")
# gold usage in train
rows = [json.loads(l) for l in open("train/train.jsonl", encoding="utf-8")]
calls = 0; use_long = use_nest = 0; samp_long = samp_nest = 0
for r in rows:
    gl = r.get("tool_calls") or r.get("gold_tool_calls") or []
    hl = hn = False
    for c in gl:
        calls += 1
        for k in (c.get("arguments") or {}):
            if (c["name"], k) in tr[1]: use_long += 1; hl = True
            if (c["name"], k) in tr[2]: use_nest += 1; hn = True
    samp_long += hl; samp_nest += hn
print(f"train rows {len(rows)}, gold calls {calls}; args using long-desc params {use_long} ({samp_long} samples); nested params {use_nest} ({samp_nest} samples)")
print("keys of a row:", list(rows[0].keys()))
for split, res in (("train", tr), ("public_test", pt)):
    print(f"\n-- {split} long-desc examples (cut at 80 shown as |):")
    for name, k, d in res[3][:8]:
        print(f"  {name}.{k}: {d[:80]}|{d[80:]}")
    print(f"-- {split} nested examples:")
    for name, k, s in res[4][:6]:
        print(f"  {name}.{k}: {s}")

print("\nlabel sample:", json.dumps(rows[0]["label"], ensure_ascii=False)[:300])
def gold_calls(r):
    L = r["label"]
    if isinstance(L, dict):
        L = L.get("tool_calls") or L.get("calls") or []
    return L
calls = ul = un = sl = sn = 0
for r in rows:
    hl = hn = False
    for c in gold_calls(r):
        calls += 1
        for k in (c.get("arguments") or {}):
            if (c["name"], k) in tr[1]: ul += 1; hl = True
            if (c["name"], k) in tr[2]: un += 1; hn = True
    sl += hl; sn += hn
print(f"train gold calls {calls}; args on long-desc params {ul} in {sl} samples; nested {un} in {sn} samples")
unseen_long = [(n, k) for n, k in pt[1] if n not in tr[0]]
print("public long-desc params on tools NOT in train:", unseen_long)
print("public nested params on tools NOT in train:", [(n, k) for n, k in pt[2] if n not in tr[0]])
