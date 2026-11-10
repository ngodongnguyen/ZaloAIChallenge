"""(1) TRAIN gold: precision of rule-035's date parser per (tool, param) over every date/datetime argument.
(2) PUBLIC X1 traces: how often the model's date disagrees with the parser, per tool (label-free)."""
import collections, json, re, sys
from pathlib import Path
sys.path.insert(0, "C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output")
import action_normalizer as an
R = Path("C:/Project/zalo_research/loop/runs_work/k015-pub-x1/output/lm_q35_fuse2")
D = Path("C:/Project/zalo_ai/data/LifeMate/train+public_test")
DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
FIXED = {"calendar.update_event", "ride_hailing.book", "reminders.create", "alarm.create"}  # rule 035 already edits these

def n_date_phrases(req):
    req = an.text(req)
    pats = [r"ngày\s+\S+\s+tháng\s+\S+", r"\b(?:ngày|hôm|sáng|chiều|trưa|tối|đêm)\s+mai\b", r"(?:hôm|sáng|chiều|trưa|tối|đêm) nay", r"thứ\s+(?:hai|ba|tư|năm|sáu|bảy|[2-7])|chủ nhật", r"\b(?:ngày )?(?:mốt|kia)\b", r"mùng\s+\S+"]
    return sum(len(re.findall(p, req)) for p in pats)

def parsed(req, cur):
    now = an._datetime(cur)
    return an._date(an.text(req), now) if now else None

def dates_in(args):
    out = []
    for k, v in (args or {}).items():
        if isinstance(v, str):
            m = DATE.match(v)
            if m: out.append((k, m[1]))
    return out

rows = [json.loads(l) for l in open(D / "train/train.jsonl", encoding="utf-8")]
T = collections.defaultdict(collections.Counter); bad = collections.defaultdict(list)
for r in rows:
    d = parsed(r["audio_text"], r["context"]["current_time"])
    single = n_date_phrases(r["audio_text"]) == 1
    for c in r["label"]["tool_calls"]:
        for k, v in dates_in(c.get("arguments")):
            key = (c["name"], k)
            t = T[key]; t["n"] += 1
            if d is None: t["no_parse"] += 1; continue
            tag = "1" if single else "m"
            if str(d) == v: t["agree" + tag] += 1
            else:
                t["dis" + tag] += 1
                if single and len(bad[key]) < 2: bad[key].append((r["id"], r["context"]["current_time"][:10], r["audio_text"][:90], v, str(d)))
print("TRAIN gold: parser vs gold date, per tool.param  (1 = request has exactly one date phrase, m = several)")
tot = collections.Counter()
for key, t in sorted(T.items(), key=lambda x: -x[1]["n"]):
    if t["n"] >= 5:
        print(f"  {key[0]+'.'+key[1]:38s} n={t['n']:4d} no_parse={t['no_parse']:4d} | single: agree {t['agree1']:3d} dis {t['dis1']:3d} | multi: agree {t['agreem']:3d} dis {t['dism']:3d}" + ("   [035]" if key[0] in FIXED else ""))
    for k, v in t.items(): tot[(key[0] in FIXED, k)] += v
print("  TOTAL rule-035 tools:", {k: v for (f, k), v in tot.items() if f}); print("  TOTAL other tools   :", {k: v for (f, k), v in tot.items() if not f})
for key, b in bad.items():
    for x in b: print("   single-date disagreement:", key, x)

prow = {json.loads(l)["id"]: json.loads(l) for l in open(D / "public_test/public_test.jsonl", encoding="utf-8")}
tr = {}
for p in sorted((R / "public").glob("traces.shard*.jsonl")):
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        if "id" in x: tr[x["id"]] = x
P = collections.defaultdict(collections.Counter); samples = collections.defaultdict(set)
for qid, t in tr.items():
    d = parsed(t["request"], prow[qid]["context"]["current_time"])
    single = n_date_phrases(t["request"]) == 1
    for s in t["steps"]:
        if s["kind"] != "call": continue
        for k, v in dates_in(s["arguments"]):
            key = (s["name"], k); c = P[key]; c["n"] += 1
            if d is None: c["no_parse"] += 1; continue
            tag = "1" if single else "m"
            if str(d) == v: c["agree" + tag] += 1
            else: c["dis" + tag] += 1; samples[tag].add(qid); samples[(tag, s["name"] in FIXED)].add(qid)
print("\nPUBLIC X1 (final calls, i.e. after rule 035 for its 4 tools): model date vs parser")
for key, c in sorted(P.items(), key=lambda x: -(x[1]["dis1"] + x[1]["dism"])):
    if c["dis1"] + c["dism"]:
        print(f"  {key[0]+'.'+key[1]:38s} n={c['n']:4d} no_parse={c['no_parse']:4d} | single: agree {c['agree1']:3d} dis {c['dis1']:3d} | multi: agree {c['agreem']:3d} dis {c['dism']:3d}" + ("   [035]" if key[0] in FIXED else ""))
print("  samples with a single-date disagreement:", len(samples["1"]), "| of which in non-035 tools:", len(samples[("1", False)]), "| multi-date disagreement samples:", len(samples["m"]))
