"""Paired clean/ASR analysis from artifacts; never loads a model."""
from __future__ import annotations
import json
import random
from pathlib import Path
from .common import atomic_write_json,atomic_write_text,load_jsonl,dumps
from .provenance import digest,RUNTIME_KEYS


def paired_contract(cfg,manifest):
    common={k:v for k,v in cfg.items() if k not in RUNTIME_KEYS|{'mode','asr_expectation'}}
    return {'schema':'lm-paired-v1','common':digest({'cfg':common,'manifest':manifest['manifest_sha256'],'input':manifest['input_sha256'],'code':manifest['code_sha256']}),'treatment':cfg['mode']}


def checked_scores(directory,ids):
    p=Path(directory)/'per_id_scores.jsonl'
    rows=load_jsonl(p) if p.exists() else [];out={}
    for row in rows:
        if row['id'] not in ids:raise ValueError('unknown comparison ID')
        if row['id'] in out:raise ValueError('duplicate comparison ID')
        out[row['id']]=row
    return out


def compare_paired(clean_dir,e2e_dir,manifest_path):
    clean,e2e=Path(clean_dir),Path(e2e_dir);manifest=json.loads(Path(manifest_path).read_text());ids=manifest['selected_ids']
    contracts=[json.loads((d/'comparison_contract.json').read_text()) for d in (clean,e2e)]
    if any(c.get('schema')!='lm-paired-v1' for c in contracts) or contracts[0]['common']!=contracts[1]['common']:
        raise ValueError('paired common provenance differs')
    if [c['treatment'] for c in contracts]!=['diagnostic','e2e']:raise ValueError('wrong paired transcript treatments')
    rows=[checked_scores(d,set(ids)) for d in (clean,e2e)]
    reports=[json.loads((d/'merge_report.json').read_text()) for d in (clean,e2e)]
    complete=all(r['baseline_complete'] for r in reports) and all(set(r)==set(ids) and not any(v.get('pending') for v in r.values()) for r in rows)
    result={'comparison_complete':complete,'n':len(ids),'sources':[str(clean),str(e2e)],'common':contracts[0]['common']}
    if complete:
        per=[{'id':i,'diagnostic':rows[0][i]['score'],'e2e':rows[1][i]['score'],'delta':rows[1][i]['score']-rows[0][i]['score']} for i in ids]
        delta=[r['delta'] for r in per];n=len(delta)
        rng=random.Random(2026)
        boot=sorted(sum(rng.choices(delta,k=n))/n for _ in range(2000)) if n else []
        result.update(mean_delta=sum(delta)/n if n else None,delta_points=100*sum(delta)/n if n else None,
                      improved=sum(d>0 for d in delta),worsened=sum(d<0 for d in delta),unchanged=sum(d==0 for d in delta),
                      bootstrap_ci95=[100*boot[49],100*boot[1949]] if boot else None)
        atomic_write_text(clean.parent/'paired_per_id.jsonl',''.join(dumps(r)+'\n' for r in per))
    atomic_write_json(clean.parent/'paired_report.json',result)
    return result
