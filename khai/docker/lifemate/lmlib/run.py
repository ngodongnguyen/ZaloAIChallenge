"""Lane B worker: `python -m lmlib.run --config cfg.json --shard I`.

mode diagnostic: train ids, clean audio_text transcripts (separates planner errors from ASR errors; not end-to-end)
mode e2e:        train ids, transcripts from the ASR cache (cfg.asr_cache_dirs)
mode public:     every id of the split (public_test), transcripts from the ASR cache; output -> submission.jsonl
One durable record per sample (tool_calls + state_hash straight from the sample's ToolEnv); a sample interrupted
mid-way is redone from a fresh ToolEnv in the next session. Samples whose ToolEnv cannot be created stay retryable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .agent import AgentConfig, Catalog, Episode, run_episodes
from .asr import gold_texts, launch as _launch, load_cache
from .common import DurableJsonl, Deadline, atomic_write_json, atomic_write_text, config_hash, dumps, env_info, read_jsonl_tolerant, set_thread_env, shard_of
from .data import make_manifest, load_rows, resolve_split_dir, audio_paths
from .provenance import semantic_hash, collect_shards
from .common import session_deadline, can_start, MemoryMonitor

RUN_IGNORE = ("shard_index", "num_shards", "out_dir", "resume", "wallclock_s", "parent_run", "notes", "input_roots", "split_dir", "asr_cache_dirs")


def import_zaic(split_dir: Path):
    """zaic_tools of this split (LIVE_APPS / FREE_TEXT_KEYS differ between splits)."""
    sys.path.insert(0, str(split_dir))
    for m in [m for m in sys.modules if m == "zaic_tools" or m.startswith("zaic_tools.")]:
        del sys.modules[m]
    import zaic_tools

    return zaic_tools


def select_rows(cfg: dict, rows: list[dict]) -> list[dict]:
    subset = cfg.get("subset", "all")
    if subset != "all":
        if isinstance(subset, list):
            keep = set(subset)
        else:
            ids = make_manifest(rows, seed=cfg.get("manifest_seed", 2026))["ids"]
            keep = set().union(*(ids[s] for s in subset.split("+")))
        rows = [r for r in rows if r["id"] in keep]
    if cfg.get("limit"):
        rows = rows[: int(cfg["limit"])]
    return rows


def transcripts_for(cfg: dict, rows: list[dict]) -> dict[str, str]:
    if cfg["mode"] == "diagnostic":
        return gold_texts(rows)
    if cfg.get("strict_dev"):
        from .asr import load_verified_transcripts
        need = sorted({p for row in rows for p in audio_paths(row)})
        # Verify the full cache once against its complete manifest, then select this shard's audio.
        expected = cfg['asr_expectation']
        import json
        root = Path(cfg['asr_cache_dirs'][0])
        manifest = json.loads((root/'audio_manifest.json').read_text())
        texts = load_verified_transcripts(root, expected, manifest['audio_ids'])
        if set(need) - set(texts): raise ValueError('missing history/final transcript')
        return {p:texts[p] for p in need}
    return load_cache(cfg.get("asr_cache_dirs", [cfg["out_dir"]]), cfg["split"], cfg.get("asr_backend"))



def inference_row(row: dict, mode: str) -> dict:
    import copy
    result=copy.deepcopy(row)
    result.pop('label',None)
    if mode != 'diagnostic':
        result.pop('audio_text',None)
        for turn in result.get('history',[]):turn.pop('audio_text',None)
    return result

def run_hash(cfg: dict) -> str:
    return semantic_hash(cfg)


def work(cfg: dict, shard_index: int, llm=None) -> dict:
    set_thread_env(int(cfg.get("cpu_threads", 1)))
    deadline = session_deadline(cfg)
    monitor = MemoryMonitor()
    split_dir = resolve_split_dir(cfg)
    zt = import_zaic(split_dir)
    root = split_dir.parent
    rows = select_rows(cfg, load_rows(split_dir))
    n = int(cfg.get("num_shards", 1))
    rows = [r for r in rows if shard_of(r["id"], n) == shard_index]
    out = Path(cfg["out_dir"])
    preds = DurableJsonl(out / f"preds.shard{shard_index}.jsonl", run_hash(cfg))
    traces = DurableJsonl(out / f"traces.shard{shard_index}.jsonl", run_hash(cfg))
    done = preds.done_ids() if cfg.get("resume", True) else set()
    todo = [r for r in rows if r["id"] not in done]
    texts = transcripts_for(cfg, rows)
    missing = [r["id"] for r in todo if any(p not in texts for p in audio_paths(r))]
    if missing and not cfg.get("allow_missing_transcripts", False):
        raise RuntimeError(f"{len(missing)} samples have no transcript for the final audio (e.g. {missing[:5]}); run ASR first")
    catalog = Catalog(json.loads((split_dir / f"{split_dir.name}_tools_catalog.json").read_text(encoding="utf-8")))
    acfg = AgentConfig(**cfg.get("agent", {}))
    fs_cfg = cfg.get("fewshot") or {}
    fewshot = None
    if int(fs_cfg.get("k", 0)) > 0 and todo:
        from .fewshot import FewShot, pool_rows

        fewshot = FewShot(pool_rows(cfg, split_dir, load_rows, make_manifest), k=int(fs_cfg["k"]),
                          result_chars=int(fs_cfg.get("result_chars", 200)), history_chars=int(fs_cfg.get("history_chars", 300)))
        print(f"[agent shard {shard_index}] few-shot pool {len(fewshot.rows)} train samples, k={fewshot.k}", flush=True)
    t_load = time.time()
    if llm is None and todo and can_start(deadline,cfg.get("batch_estimate_s",0)):
        from .llm import make_llm

        llm = make_llm(cfg["llm"])
    load_s = time.time() - t_load
    bs = int(cfg.get("admission_wave_size",cfg.get("batch_size", 16)))
    n_done, stopped, t_run = 0, False, time.time()
    for b in range(0, len(todo), bs):
        if not can_start(deadline,cfg.get("batch_estimate_s",0)):
            stopped = True
            break
        eps = []
        for r in todo[b : b + bs]:
            try:
                env = zt.ToolEnv(split_dir.name, r["id"], root=root)
            except Exception as e:
                preds.append({"id": r["id"], "status": "retryable", "error": f"ToolEnv: {type(e).__name__}: {e}"})
                continue
            request = texts.get(r["audio"], "")
            examples = fewshot.render(request, set(r["context"].get("installed_apps", {})), exclude_id=r["id"]) if fewshot else ""
            eps.append(Episode(inference_row(r,cfg["mode"]), request, env, time.time(), asr_s=0.0 if cfg.get("strict_dev") else float(cfg.get("asr_s_per_sample",0)), examples=examples))
        run_episodes(eps, llm, catalog, texts, acfg)
        for e in eps:
            calls, h = e.env.get_tool_calls(), e.env.get_state_hash()
            preds.append({"id": e.row["id"], "status": "completed", "tool_calls": calls, "state_hash": h, "execution_id":cfg.get("execution_id")})
            traces.append({"id": e.row["id"], "status": "completed", "request": e.request, "finished": e.finished, "steps": e.steps,
                           "gen_tokens": e.gen_tokens, "llm_s": round(e.llm_s, 2), "guards": e.guards, "wall_s": round(time.time() - e.t0, 2), "execution_id":cfg.get("execution_id"), "proposal_schema_errors":e.invalid})
            n_done += 1
        print(f"[agent shard {shard_index}] {b + len(eps)}/{len(todo)} elapsed {deadline.elapsed():.0f}s", flush=True)
    preds.close()
    traces.close()
    summary = {"shard": shard_index, "samples_in_shard": len(rows), "already_done": len(done), "completed_now": n_done,
               "stopped_early_by_wallclock": stopped, "missing_transcripts": len(missing), "model_load_s": round(load_s, 1),
               "run_hash":run_hash(cfg), "peak_vram_mb":monitor.close(), "execution_id":cfg.get("execution_id"),
               "run_s": round(time.time() - t_run, 1), "s_per_sample": round((time.time() - t_run) / max(n_done, 1), 2), "env": env_info()}
    atomic_write_json(out / f"summary.shard{shard_index}.json", summary)
    return summary


def launch(cfg_path: str, cfg: dict, gpus: list[int], lib_root: str, python: str | None = None) -> list[int]:
    """`python`: interpreter of the agent workers (the vLLM venv when it works)."""
    return _launch(cfg_path, cfg, gpus, lib_root, module="lmlib.run", python=python)


def merge(cfg: dict, finalize: bool = False) -> dict:
    """Validate before completing, score against the entire frozen manifest, never invent hashes."""
    split_dir=resolve_split_dir(cfg);zt=import_zaic(split_dir);out=Path(cfg['out_dir'])
    rows=select_rows(cfg,load_rows(split_dir));ids=[r['id'] for r in rows]
    raw=collect_shards(out,'preds.shard*.jsonl',run_hash(cfg),ids)
    traces=collect_shards(out,'traces.shard*.jsonl',run_hash(cfg),ids)
    catalog_json=json.loads((split_dir/f'{split_dir.name}_tools_catalog.json').read_text())
    catalog=Catalog(catalog_json);recs={};invalid={}
    for qid,rec in raw.items():
        if rec.get('status')!='completed':continue
        if not isinstance(rec.get('tool_calls'),list) or not isinstance(rec.get('state_hash'),str) or len(rec['state_hash'])!=64:
            invalid[qid]='invalid exported calls/hash';continue
        env=zt.ToolEnv(split_dir.name,qid,root=split_dir.parent)
        try:errors=[v for v in zt.schema_validate(rec['tool_calls'],catalog_json,env.allowed) if not v['ok']]
        except (KeyError,TypeError,ValueError) as e:errors=[str(e)]
        if errors:invalid[qid]=errors
        else:recs[qid]=rec
    pending=[i for i in ids if i not in recs]
    report={'n':len(ids),'expected_n':len(ids),'completed':len(recs),'completed_n':len(recs),
            'pending':len(pending),'pending_n':len(pending),'pending_head':pending[:20],
            'baseline_complete':not pending and not invalid,'run_hash':run_hash(cfg),
            'schema_errors':len(invalid),'output_schema_errors':invalid,
            'proposal_schema_errors':sum(t.get('proposal_schema_errors',0) for t in traces.values()),'submission':None}
    if report['baseline_complete']:
        text=''.join(dumps({k:recs[i][k] for k in ('id','tool_calls','state_hash')})+'\n' for i in ids)
        atomic_write_text(out/'submission.jsonl',text);report['submission']=str(out/'submission.jsonl')
        from .common import sha256_file
        report['prediction_sha256']=sha256_file(out/'submission.jsonl')
    elif (out/'submission.jsonl').exists():
        (out/'submission.jsonl').unlink()  # invalidate a stale final export; shard checkpoints remain intact
    if rows and 'label' in rows[0]:
        from .scorer import gold_hash,sample_score
        per=[];groups=defaultdict(list)
        for row in rows:
            qid=row['id'];rec=recs.get(qid);gold=row['label']['tool_calls']
            if rec:
                sc=sample_score(rec['tool_calls'],rec['state_hash'],gold,gold_hash(zt.ToolEnv,split_dir.name,qid,split_dir.parent,gold),catalog.fuzzy_params)
            else:sc={'score':0.,'hash_ok':False,'tool_f1_before_gate':0.,'M':0,'U':0,'G':len(gold)}
            kinds={catalog.tools.get(c['name'],{}).get('kind') for c in gold}
            group='empty' if not gold else ('ask' if any(c['name']=='sys.ask_missing_info' for c in gold) else ('write' if 'write' in kinds else 'read_only'))
            sc.update(id=qid,pending=rec is None,group=group,has_history=bool(row.get('history')),finished=traces.get(qid,{}).get('finished'))
            per.append(sc);groups[group].append(sc['score']);groups['history' if sc['has_history'] else 'no_history'].append(sc['score'])
        n=len(ids);total=sum(s['score'] for s in per)
        report.update(score=100*total/n if n else None,score_full_manifest=100*total/n if n else None,
                      score_completed_only=100*total/len(recs) if recs else None,
                      hash_ok_rate=sum(s['hash_ok'] for s in per)/n if n else None,
                      hash_ok_rate_full_manifest=sum(s['hash_ok'] for s in per)/n if n else None,
                      tool_f1_before_gate=sum(s['tool_f1_before_gate'] for s in per)/n if n else None,
                      by_group={k:{'n':len(v),'score':100*sum(v)/len(v) if v else None} for k,v in groups.items()},
                      finished_counts=dict(Counter(s['finished'] for s in per)))
        atomic_write_text(out/'per_id_scores.jsonl',''.join(dumps(s)+'\n' for s in per))
    atomic_write_json(out/'merge_report.json',report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--shard", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    print(json.dumps(work(cfg, a.shard), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()