import json, re, difflib, collections
def load(p):
    d = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if "id" in r and r.get("text") is not None: d[r["id"]] = r["text"]
    return d
W = load("loop/runs_work/k103b-asr-large/output/lm_q35_large/asr/asr_public_test_whisper_full.shard0.jsonl")
G = load("loop/runs_work/k101-gip-full/output/gip_full/lr15/asr_public_test_gipft_lr15_beam.shard0.jsonl")
F = load("kiet/fused/asr_public_test_whisper_full.shard0.jsonl")
norm = lambda s: re.sub(r"[^\w\s]", " ", s.lower()).split()
fin = [k for k in F if re.search(r"/public_\d+\.wav$", k)]
print("final clips", len(fin), "W", sum(k in W for k in fin), "G", sum(k in G for k in fin))
agree = 0; diff_spans = 0; n_spans = []; kinds = collections.Counter(); ex = []
neg = {"không", "đừng", "chưa", "thôi", "hủy", "huỷ", "tắt", "bật", "cắt", "dừng", "xóa", "xoá", "mở", "nếu", "thì"}
f_eq_w = f_eq_g = 0
for k in fin:
    w, g, f = norm(W.get(k, "")), norm(G.get(k, "")), norm(F[k])
    f_eq_w += f == w; f_eq_g += f == g
    if w == g: agree += 1; continue
    sm = difflib.SequenceMatcher(a=w, b=g, autojunk=False)
    spans = [(w[i1:i2], g[j1:j2]) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    n_spans.append(len(spans))
    for a, b in spans:
        toks = set(a) | set(b)
        if any(t.isdigit() for t in toks) or toks & {"một","hai","ba","bốn","năm","sáu","bảy","tám","chín","mười","rưỡi","giờ","phút"}: kinds["số/giờ"] += 1
        elif toks & neg: kinds["phủ định/hành động/điều kiện"] += 1
        else: kinds["khác"] += 1
    if len(ex) < 12: ex.append((k.split("/")[1], spans[:3]))
n = len(fin)
print(f"W==G (normalized words) {agree}/{n} ({agree/n:.0%}); disagree {n-agree}; spans/sample median {sorted(n_spans)[len(n_spans)//2]}, mean {sum(n_spans)/len(n_spans):.1f}")
print(f"fused==W {f_eq_w}, fused==G {f_eq_g}")
print("span kinds", dict(kinds))
for e in ex: print(" ", e)
filler = set("nhé nghe nha nhá giúp cho mình tôi ơi ạ à ừ ờ đi ấy đấy với bạn em anh chị rồi thế vậy cái luôn này kia là thì mà và nhỉ hả ha".split())
cnt = 0; tot_sp = 0
for k in fin:
    w, g = norm(W[k]), norm(G[k])
    if w == g: continue
    sm = difflib.SequenceMatcher(a=w, b=g, autojunk=False)
    sp = [(w[i1:i2], g[j1:j2]) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != "equal"]
    sp = [s for s in sp if not (set(s[0]) | set(s[1])) <= filler]
    if sp: cnt += 1; tot_sp += len(sp)
print(f"samples with a non-filler disagreement: {cnt}/634, spans {tot_sp}")
