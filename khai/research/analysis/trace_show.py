import json, sys
from pathlib import Path
R = Path("C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output/lm_q35_fuse2")
tr = {}
for p in sorted((R / "public").glob("traces.shard*.jsonl")):
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if "id" in r: tr[r["id"]] = r
for qid in sys.argv[1:]:
    t = tr[qid]
    print(f"\n### {qid} [{t['finished']}] {t['request']}")
    for s in t["steps"]:
        if s["kind"] == "call":
            print("  CALL", s["name"], json.dumps(s["arguments"], ensure_ascii=False), "->", json.dumps(s["result"], ensure_ascii=False)[:260])
        else:
            print("  REFUSED", s.get("guard"), json.dumps(s.get("proposal"), ensure_ascii=False)[:120])
