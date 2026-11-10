"""Content fingerprints and strict shard collection; execution metadata is separate."""
from __future__ import annotations
import hashlib
import inspect
import json
import shutil
from pathlib import Path
from .common import atomic_write_json, read_jsonl_tolerant, sha256_file

RUNTIME_KEYS = {'execution_id','parent_execution_id','account_alias','kaggle_version','timestamp','out_dir','input_roots','split_dir','cache_dir','asr_cache_dirs','resume_from_dirs','resume','wallclock_s','session_wallclock_s','session_started_epoch','session_deadline_epoch','export_reserve_s','batch_estimate_s','preflight_dirs','control_dir','candidate_dir','lib_root','llm_python','executor_python','num_gpus','shard_index','notes','parent_run','source_execution','source_version','asr_expectation','code_sha256','verify_reuse','asr_reused_from'}

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,default=str,separators=(',',':')).encode()).hexdigest()

def source_hash(obj):
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()

def package_hash(package_dir):
    return digest({p.name:sha256_file(p) for p in sorted(Path(package_dir).glob('*.py')) if p.name not in {'regression.py'}})

def tree_hash(directory):
    root=Path(directory).resolve()
    records={}
    for p in sorted(root.rglob('*')):
        if p.is_file():
            if not p.resolve().is_relative_to(root):raise ValueError(f'source symlink escapes root: {p}')
            records[str(p.relative_to(root))]=sha256_file(p)
    return digest(records)

def semantic_hash(cfg):
    semantic={k:v for k,v in cfg.items() if k not in RUNTIME_KEYS}
    if cfg.get('experiment_id') and cfg.get('experiment') != cfg['experiment_id']:
        raise ValueError('experiment and experiment_id must agree')
    # Interpreter and source identities are content-addressed in preflight/manifest, never by mount path.
    semantic['code_sha256']=cfg.get('code_sha256') or package_hash(Path(__file__).parent)
    if cfg.get('asr_expectation'):
        semantic['asr_content_key']=cfg['asr_expectation']['content_key']
    return digest(semantic)

def freeze_json(path,value):
    p=Path(path)
    if p.exists() and json.loads(p.read_text()) != value:raise ValueError(f'frozen artifact differs: {p}')
    atomic_write_json(p,value)
    return value

def collect_shards(out_dir,pattern,expected_hash=None,allowed_ids=None):
    records={};expected=set(allowed_ids) if allowed_ids is not None else None
    for p in sorted(Path(out_dir).glob(pattern)):
        rows,_=read_jsonl_tolerant(p)
        header=rows[0].get('_header') if rows else None
        if not header or (expected_hash is not None and header.get('run_hash')!=expected_hash):
            raise ValueError(f'shard header mismatch: {p}')
        if expected_hash is None:expected_hash=header.get('run_hash')
        for rec in rows[1:]:
            qid=rec.get('id')
            if expected is not None and qid not in expected:raise ValueError(f'unknown ID {qid} in {p}')
            previous=records.get(qid)
            if previous and previous.get('status')=='completed':
                if rec.get('status')!='completed' or digest({k:v for k,v in previous.items() if k not in {'execution_id'}})!=digest({k:v for k,v in rec.items() if k not in {'execution_id'}}):
                    raise ValueError(f'conflicting completed ID: {qid}')
            records[qid]=rec
    return records

def restore_outputs(dirs,destination):
    """Copy explicitly attached checkpoint roots, never scan all inputs or overwrite another lineage."""
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=True)
    for directory in dirs:
        src=Path(directory)
        if not src.is_dir():raise FileNotFoundError(src)
        for p in src.rglob('*'):
            if not p.is_file() or p.suffix not in {'.json','.jsonl'}:continue
            target=dest/p.relative_to(src)
            if target.exists():
                if target.read_bytes()!=p.read_bytes():
                    if p.name in {'environment.json','wheels_manifest.json'}:continue
                    raise ValueError(f'resume destination already differs: {target}')
            else:
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
