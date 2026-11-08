"""Rewrite big spoken numbers in an --asr-cache jsonl ({id, text}) as digits: 'một trăm hai mươi bảy triệu' -> '127 triệu'.
python scripts/digitize_asr.py out/asr_gipformer_ft_holdout.jsonl out/asr_gipformer_ft_holdout_dig.jsonl"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from vinum import digitize  # noqa: E402

with open(sys.argv[1], encoding="utf-8") as f, open(sys.argv[2], "w", encoding="utf-8") as g:
    for line in f:
        r = json.loads(line)
        r["text"] = digitize(r["text"])
        g.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", sys.argv[2])
