"""Split the train samples into K folds by app, for out-of-fold ASR transcripts (scripts/gipformer_oof.sh).

A fold model never saw the audio of its fold nor the apps in it, like the ASR on public_test (new speakers, new apps).
Samples are grouped by their first app (src/train/split.py's apps_of), groups go to the smallest fold, largest group first.
Writes cache/fold_<k>.txt (one id per line)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
ap.add_argument("--split", default="train")
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--out-dir", default="cache")
args = ap.parse_args()

rows = [json.loads(l) for l in open(Path(args.root) / args.split / f"{args.split}.jsonl", encoding="utf-8")]


def apps_of(r):
    return {c["name"].split(".")[0] for c in r["label"]["tool_calls"] if not c["name"].startswith("sys.")}


groups = defaultdict(list)
for r in rows:
    a = sorted(apps_of(r))
    groups[a[0] if a else "_" + r["id"]].append(r["id"])  # samples without an app are their own group

folds = [[] for _ in range(args.k)]
for _, ids in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
    min(folds, key=len).extend(ids)

out = Path(args.out_dir)
out.mkdir(exist_ok=True, parents=True)
for k, ids in enumerate(folds):
    (out / f"fold_{k}.txt").write_text("\n".join(ids))
print("samples:", len(rows), " fold sizes:", [len(f) for f in folds])
