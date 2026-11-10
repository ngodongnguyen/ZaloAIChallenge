"""Soft self-consistency for Kiet's public agent (lm-A-060), applied as string patches to the notebook's own lmlib files.

Per sample: candidate 0 is the usual greedy episode; candidates 1..n-1 are full episodes sampled at `temp` (top_p 0.95),
each on its own fresh ToolEnv. vLLM returns the log-prob of every generated token, summed over all steps of an
episode. Selection modes (Wang et al., ACL 2024 "Soft Self-Consistency"; Taubenfeld et al. 2025):
  greedy  candidate 0 (control: should reproduce the plain run)
  softsc  highest mean token log-prob over the whole episode
  wvote   group candidates by identical tool_calls, weight = sum of exp(mean log-prob), best group
  vote    plain majority of identical tool_calls
Ties go to the greedy candidate. The chosen candidate is written to preds/traces (main mode = softsc); every candidate
goes to cands.shard*.jsonl so the other modes can be rebuilt and replayed after the run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kiet_run import replace_once  # noqa: E402

MODES = ("greedy", "softsc", "wvote", "vote")


def patch_llm(src):
    src = replace_once(src, "    finish: str  # stop | length | too_long | error\n",
                       "    finish: str  # stop | length | too_long | error\n    logp: float = 0.0  # softsc: summed token log-prob\n")
    old = """            sp = self._SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=0)
            res = self.llm.generate([prompts[i] for i in todo], sp, use_tqdm=False)
            for i, r in zip(todo, res):
                o = r.outputs[0]
                outs[i] = GenOut(o.text, lens[i], len(o.token_ids), "length" if o.finish_reason == "length" else "stop")"""
    new = """            scp = getattr(self, "sc_params", None)  # softsc: [(temperature, seed)] per conversation
            if scp:
                sp = [self._SamplingParams(temperature=scp[i][0], top_p=0.95 if scp[i][0] > 0 else 1.0,
                                           max_tokens=max_tokens, seed=scp[i][1], logprobs=0) for i in todo]
            else:
                sp = self._SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=0, logprobs=0)
            res = self.llm.generate([prompts[i] for i in todo], sp, use_tqdm=False)
            for i, r in zip(todo, res):
                o = r.outputs[0]
                lp = o.cumulative_logprob
                if lp is None and o.logprobs:
                    lp = sum(d[t].logprob for d, t in zip(o.logprobs, o.token_ids) if d and t in d)
                outs[i] = GenOut(o.text, lens[i], len(o.token_ids), "length" if o.finish_reason == "length" else "stop",
                                 float(lp or 0.0))"""
    return replace_once(src, old, new)


def patch_agent(src):
    src = replace_once(src, "    guards: dict = field(default_factory=dict)  # guard name -> times it refused a proposal\n",
                       "    guards: dict = field(default_factory=dict)  # guard name -> times it refused a proposal\n"
                       "    cand: int = 0  # softsc: candidate index (0 = greedy)\n"
                       "    temp: float = 0.0\n    seed: int = 0\n    logp: float = 0.0\n")
    src = replace_once(src, "        outs = llm.generate(convs, cfg.max_new_tokens)\n",
                       "        llm.sc_params = [(e.temp, e.seed * 100 + step) for e in active] if any(e.temp > 0 for e in active) else None\n"
                       "        outs = llm.generate(convs, cfg.max_new_tokens)\n")
    return replace_once(src, "            e.gen_tokens += o.output_tokens\n",
                        "            e.gen_tokens += o.output_tokens\n            e.logp += getattr(o, 'logp', 0.0)\n")


def patch_run(src):
    src = replace_once(src, "import argparse\nimport json\n", "import argparse\nimport json\nimport math\nimport zlib\n")
    src = replace_once(src, """    traces = DurableJsonl(out / f"traces.shard{shard_index}.jsonl", run_hash(cfg))\n""",
                       """    traces = DurableJsonl(out / f"traces.shard{shard_index}.jsonl", run_hash(cfg))
    SC = cfg.get("sc") or {}
    n_c = int(SC.get("n", 1))
    cands = DurableJsonl(out / f"cands.shard{shard_index}.jsonl", run_hash(cfg)) if n_c > 1 else None
""")
    start = "        eps = []\n        for r in todo[b : b + bs]:\n"
    end = "    preds.close()\n"
    i, j = src.index(start), src.index(end)
    body = """        eps = []
        for r in todo[b : b + bs]:
            for c in range(n_c):
                try:
                    env = zt.ToolEnv(split_dir.name, r["id"], root=root)
                except Exception as e:
                    if c == 0:
                        preds.append({"id": r["id"], "status": "retryable", "error": f"ToolEnv: {type(e).__name__}: {e}"})
                    break
                request = texts.get(r["audio"], "")
                examples = fewshot.render(request, set(r["context"].get("installed_apps", {})), exclude_id=r["id"]) if fewshot else ""
                ep = Episode(inference_row(r,cfg["mode"]), request, env, time.time(), asr_s=0.0 if cfg.get("strict_dev") else float(cfg.get("asr_s_per_sample",0)), examples=examples)
                ep.cand, ep.temp = c, (0.0 if c == 0 else float(SC.get("temp", 0.7)))
                ep.seed = zlib.crc32(f"{r['id']}:{c}".encode()) % 100000
                eps.append(ep)
        run_episodes(eps, llm, catalog, texts, acfg)
        groups = {}
        for e in eps:
            groups.setdefault(e.row["id"], []).append(e)
        for qid, es in groups.items():
            recs = []
            for e in es:
                calls, h = e.env.get_tool_calls(), e.env.get_state_hash()
                recs.append({"cand": e.cand, "temp": e.temp, "logp": e.logp, "gen_tokens": e.gen_tokens,
                             "pred": {"id": qid, "status": "completed", "tool_calls": calls, "state_hash": h, "execution_id":cfg.get("execution_id")},
                             "trace": {"id": qid, "status": "completed", "request": e.request, "finished": e.finished, "steps": e.steps,
                                       "gen_tokens": e.gen_tokens, "llm_s": round(e.llm_s, 2), "guards": e.guards, "wall_s": round(time.time() - e.t0, 2), "execution_id":cfg.get("execution_id"), "proposal_schema_errors":e.invalid}})
            if cands is not None:
                cands.append({"id": qid, "status": "completed", "cands": recs})
            k = sc_pick(recs, SC.get("select", "softsc"))
            preds.append(recs[k]["pred"])
            traces.append(recs[k]["trace"])
            n_done += 1
        print(f"[agent shard {shard_index}] {b + len(groups)}/{len(todo)} elapsed {deadline.elapsed():.0f}s", flush=True)
"""
    src = src[:i] + body + src[j:]
    src = replace_once(src, "    preds.close()\n    traces.close()\n",
                       "    preds.close()\n    traces.close()\n    if cands is not None:\n        cands.close()\n")
    return src + '''

def _sc_key(rec):
    return json.dumps(rec["pred"]["tool_calls"], sort_keys=True, ensure_ascii=False)


def _sc_mean(rec):
    return rec["logp"] / max(rec["gen_tokens"], 1)


def sc_pick(recs, mode="softsc"):
    """Index of the chosen candidate; recs[i]["cand"] == 0 is the greedy episode and wins every tie."""
    g0 = next((i for i, r in enumerate(recs) if r["cand"] == 0), 0)
    if len(recs) == 1 or mode == "greedy":
        return g0
    if mode == "softsc":
        return max(range(len(recs)), key=lambda i: (_sc_mean(recs[i]), i == g0))
    groups = {}
    for i, r in enumerate(recs):
        groups.setdefault(_sc_key(r), []).append(i)
    w = (lambda i: math.exp(_sc_mean(recs[i]))) if mode == "wvote" else (lambda i: 1.0)
    best = max(groups.values(), key=lambda g: (sum(w(i) for i in g), g0 in g))
    return g0 if g0 in best else max(best, key=lambda i: _sc_mean(recs[i]))
'''


CELL34_EXTRA = """
# kiet_run softsc: rebuild every selection mode from the candidates and replay each like the main submission
if int((CONFIG.get('sc') or {}).get('n', 1)) > 1:
    from lmlib.run import sc_pick
    _cand, _hdr = {}, None
    for _p in sorted(PUBLIC_OUT.glob('cands.shard*.jsonl')):
        _rows = [json.loads(l) for l in _p.read_text().splitlines() if l.strip()]
        _hdr = _hdr or _rows[0]
        for _r in _rows[1:]:
            _cand[_r['id']] = _r['cands']
    if len(_cand) != 634:
        raise RuntimeError(f'softsc: {len(_cand)} candidate records, expected 634')
    _main = {json.loads(l)['id']: l for l in (WORK / 'submission.jsonl').read_text().splitlines() if l.strip()}
    _stats = {'n_cands': {}, 'distinct_calls': {}}
    for _q, _cs in _cand.items():
        _stats['n_cands'][len(_cs)] = _stats['n_cands'].get(len(_cs), 0) + 1
        _d = len({json.dumps(c['pred']['tool_calls'], sort_keys=True) for c in _cs})
        _stats['distinct_calls'][_d] = _stats['distinct_calls'].get(_d, 0) + 1
    print('SOFTSC candidates', _stats)
    for _mode in %r:
        _d = OUT / f'sc_{_mode}'
        if _d.exists(): shutil.rmtree(_d)
        _d.mkdir()
        shutil.copy2(PUBLIC_OUT / 'config.json', _d / 'config.json')
        _pick = {_q: _cs[sc_pick(_cs, _mode)] for _q, _cs in _cand.items()}
        for _kind, _field in (('preds', 'pred'), ('traces', 'trace')):
            (_d / f'{_kind}.shard0.jsonl').write_text(json.dumps(_hdr) + '\\n' + ''.join(
                json.dumps(_pick[_q][_field], ensure_ascii=False) + '\\n' for _q in sorted(_pick)))
        _rep = run_replay(PUBLIC_DIR.parent, _d, OUT / f'sc_{_mode}_fix', 'public_test')
        if _rep['n'] != 634 or not _rep['complete']:
            raise RuntimeError(f'softsc replay {_mode} incomplete')
        shutil.copy2(OUT / f'sc_{_mode}_fix' / 'submission.jsonl', WORK / f'submission_sc_{_mode}.jsonl')
        _new = {json.loads(l)['id']: l for l in (WORK / f'submission_sc_{_mode}.jsonl').read_text().splitlines() if l.strip()}
        _nonzero = sum(1 for c in _pick.values() if c['cand'] != 0)
        print('SOFTSC', _mode, 'non-greedy picks', _nonzero, '| differs from main', sum(_new[q] != _main[q] for q in _main),
              '| official_validation', _rep.get('official_validation'))
""" % (MODES,)
