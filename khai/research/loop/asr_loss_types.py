"""Where does ASR cost points? Soup r021+r026 on the 187 unseen ids: gold text (local) vs Kaggle ASR (s102, a002).
For every id that scores lower with ASR, compare the ASR run's calls with the gold label and classify the first
difference: wrong tool sequence, wrong id-like argument (picked from a tool result list), wrong free-text argument,
wrong number, wrong time/date. Entity correction against tool results can only fix the id and free-text kinds.
  python loop/asr_loss_types.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "C:/Project/zalo_research")
from harness.metric import sample_score  # noqa: E402
from harness.score import fuzzy_by_tool  # noqa: E402
from harness.split import DATA_ROOT, load_split, load_train  # noqa: E402

R = Path("C:/Project/zalo_research/loop/runs_work")
split = load_split(Path("C:/Project/zalo_research/splits/unseen_apps.json"))
rows = {r["id"]: r for r in load_train(DATA_ROOT / "train" / "train.jsonl")}
fz = fuzzy_by_tool(DATA_ROOT / "train" / "train_tools_catalog.json")


def load(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p, encoding="utf-8")}


gold_run = load(R / "local_eval" / "soup-r021-r026-gold.jsonl")
asr_run = load(R / "s102-soup-r021-r026-unseen" / "output.jsonl")


def score(r, i):
    return sample_score(r["tool_calls"], rows[i]["label"]["tool_calls"], r["state_hash"], split["gold_state_hash"][i], fz)


def kind(key, val):
    s = str(val)
    if re.fullmatch(r"[a-z]+_\d+[a-z0-9_]*", s) or key.endswith("_id") or key.endswith("_ids"):
        return "id"
    if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?|\d{4}-\d{2}-\d{2}.*", s) or "time" in key or "date" in key:
        return "time/date"
    if isinstance(val, (int, float)) or re.fullmatch(r"-?\d+(\.\d+)?", s):
        return "number"
    return "text"


types, lost, examples = Counter(), 0.0, []
ids = [i for i in asr_run if i in gold_run and i in split["gold_state_hash"]]
for i in ids:
    g, a = score(gold_run[i], i), score(asr_run[i], i)
    if a >= g:
        continue
    lost += g - a
    gold = rows[i]["label"]["tool_calls"]
    calls = asr_run[i]["tool_calls"]
    if [c["name"] for c in calls] != [c["name"] for c in gold]:
        t = "tool sequence"
        detail = f"{[c['name'] for c in calls]} vs {[c['name'] for c in gold]}"
    else:
        t, detail = "same calls, same args?", ""
        for c, gc in zip(calls, gold):
            diff = [k for k in set(c["arguments"]) | set(gc["arguments"]) if c["arguments"].get(k) != gc["arguments"].get(k)]
            if diff:
                k = diff[0]
                t = kind(k, gc["arguments"].get(k, c["arguments"].get(k)))
                detail = f"{c['name']}.{k}: {c['arguments'].get(k)!r} vs gold {gc['arguments'].get(k)!r}"
                break
    types[t] += g - a
    examples.append((t, i, round(g - a, 2), detail[:150]))

print(f"{len(ids)} ids; gold-text mean {sum(score(gold_run[i], i) for i in ids) / len(ids):.3f}, "
      f"ASR mean {sum(score(asr_run[i], i) for i in ids) / len(ids):.3f}")
print(f"points lost on ids that drop with ASR: {lost:.1f} (= {lost / len(ids):.3f} of the mean)")
for t, v in types.most_common():
    print(f"  {t:22s} {v:5.1f} points  ({v / len(ids):.3f} of the mean)")
for e in sorted(examples):
    print("   ", *e)
