"""Rebuilds lifemate/assets/train_texts.json (audio_text of every train user turn; LM of the ASR fusion).
    python make_train_texts.py <dir holding train/train.jsonl> <out json>"""
import json, sys
rows = [json.loads(l) for l in open(f"{sys.argv[1]}/train/train.jsonl", encoding="utf-8")]
t = [x.get("audio_text") for r in rows for x in [r] + [h for h in r.get("history", []) if h.get("role") == "user"] if x.get("audio_text")]
json.dump(t, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print(len(t), "texts")
