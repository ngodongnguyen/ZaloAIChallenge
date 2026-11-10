"""Freeze a serving config proven on both GPUs; never silently fall back during dev."""
from __future__ import annotations
import argparse
import gc
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from .common import atomic_write_json,sha256_file,MemoryMonitor
from .provenance import digest


def runtime_signature():
    packages={}
    for name in ('torch','transformers','vllm','pandas','pyarrow','python-calamine','numpy','soundfile','sherpa-onnx'):
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    try:
        gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip().splitlines()
    except OSError:gpu=[]
    return {'python':platform.python_version(),'packages':packages,'gpu':gpu,'cpus':os.cpu_count()}


def choose_serving(records):
    available=None;scores={}
    for record in records:
        valid={r['capacity']:r['workload_s'] for r in record['trials'] if r.get('ok')}
        available=set(valid) if available is None else available & set(valid)
        for cap,seconds in valid.items():scores.setdefault(cap,[]).append(seconds)
    if not available:raise RuntimeError('no serving configuration passed on every GPU/mode')
    totals={c:sum(scores[c])/len(scores[c]) for c in available};best=min(totals.values())
    return min(c for c in available if totals[c]<=best*1.05)


def with_capacity(llm_cfg,capacity):
    out=dict(llm_cfg)
    if out['backend']=='vllm':out.update(max_num_seqs=capacity,max_num_batched_tokens=4096,enable_chunked_prefill=True)
    else:out['batch_size']=capacity
    return out


def long_prompt(llm,index,max_tokens):
    """Different prefixes prevent prefix-cache reuse masking KV pressure."""
    target=llm.max_model_len-max_tokens-24
    if target<=0:raise ValueError('no prompt token budget')
    prefix=f'Kiểm tra bộ nhớ độc lập {index}: '
    lo,hi=0,target*12
    while lo<hi:
        mid=(lo+hi+1)//2
        conv=[{'role':'user','content':prefix+(' từ'+str(index))*mid}]
        if llm.count_tokens(conv)<=target:lo=mid
        else:hi=mid-1
    conv=[{'role':'user','content':prefix+(' từ'+str(index))*lo}]
    return conv


def calibrate(cfg,shard):
    from .llm import make_llm
    from .experiments import smoke_workload
    track=cfg['track'];limit=min(time.time()+1200,cfg.get('calibration_deadline_epoch',float('inf')))
    capacities=cfg.get('calibration_candidates') or ([1,2,4] if cfg['llm']['backend']=='vllm' else [1,2,4,8])
    records=[];last_good=None
    for capacity in capacities:
        if time.time()>=limit:break
        llm=None;monitor=MemoryMonitor();trial={'capacity':capacity,'ok':False}
        try:
            start=time.time();llm=make_llm(with_capacity(cfg['llm'],capacity));trial['model_load_s']=time.time()-start
            start=time.time();tokens=cfg['agent']['max_new_tokens']
            prompts=[long_prompt(llm,i,tokens) for i in range(max(1,capacity))]
            outputs=llm.generate(prompts,tokens)
            if len(outputs)!=len(prompts) or any(o.finish in ('error','too_long') for o in outputs):raise RuntimeError('long-prompt smoke failed')
            trial['long_prompt_tokens']=[o.prompt_tokens for o in outputs]
            trial['workload']=smoke_workload(llm,cfg,capacity)
            trial.update(ok=True,workload_s=time.time()-start)
            last_good=capacity
        except Exception as e:
            trial.update(error=f'{type(e).__name__}: {e}',workload_s=None)
        finally:
            trial['peak_vram_mb']=monitor.close();records.append(trial)
            if llm is not None:del llm
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:pass
        if not trial['ok']:break
    # A failed/OOM worker is discarded. Reverify the last good config in a fresh process before freeze.
    result={'trials':records,'runtime':runtime_signature(),'last_good':last_good,'shard':shard}
    atomic_write_json(Path(cfg['out_dir'])/f'calibration.shard{shard}.json',result)
    return result


def _spawn(cfg,python,lib_root,gpus,action='calibrate',timeout_s=None):
    out=Path(cfg['out_dir']);out.mkdir(parents=True,exist_ok=True);path=out/'preflight_config.json';atomic_write_json(path,cfg)
    processes=[];package=__package__
    for index,gpu in enumerate(gpus):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(lib_root),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
        if cfg.get('executor_python'):env['DM_EXECUTOR_PYTHON']=cfg['executor_python']
        log=open(out/f'preflight{index}.{action}.log','w')
        process=subprocess.Popen([python,'-m',package+'.preflight','--config',str(path),'--shard',str(index),'--action',action],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        processes.append((process,log))
    try:
        end=time.time()+(timeout_s if timeout_s is not None else 1200)
        for process,log in processes:
            process.wait(timeout=max(.1,end-time.time()))
            if process.returncode:raise RuntimeError(f'preflight worker failed; inspect {out}')
    finally:
        import signal
        for process,log in processes:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            if process.poll() is None:process.wait()
            log.close()


def prepare_serving(cfg,python,lib_root,gpus):
    if len(gpus)!=2:raise RuntimeError('dev presets require two GPUs; local regression never calls preflight')
    if cfg['llm']['backend'] not in ('hf','vllm') or not cfg['llm'].get('revision'):raise ValueError('resolve backend and model revision before preflight')
    out=Path(cfg['out_dir']);out.mkdir(parents=True,exist_ok=True)
    # Runtime is read using the actual worker interpreter, without allocating a GPU model.
    env=dict(os.environ,PYTHONPATH=str(lib_root),PYTHONDONTWRITEBYTECODE='1')
    script=f'from {__package__}.preflight import runtime_signature; import json; print(json.dumps(runtime_signature()))'
    current=json.loads(subprocess.check_output([python,'-c',script],env=env,text=True).splitlines()[-1])
    common={k:cfg.get(k) for k in ('track','manifest_sha256','input_sha256','code_sha256','input_fingerprints','model_manifest','agent','batch_size','cpu_threads','seed','wheels_sha256')}
    common['llm']={k:v for k,v in cfg['llm'].items() if k not in ('batch_size','max_num_seqs')}
    key=digest({'common':common,'runtime':current})
    for directory in [str(out),*cfg.get('preflight_dirs',[])]:
        p=Path(directory)/'preflight.json'
        if not p.is_file():continue
        old=json.loads(p.read_text())
        if old.get('compatibility_key')!=key:
            if Path(directory)==out:raise ValueError('existing preflight differs; use a new output lineage')
            continue
        fixed=dict(cfg,llm=old['llm'],admission_wave_size=old['capacity'],verify_reuse=True)
        _spawn(fixed,python,lib_root,gpus,action='verify',timeout_s=min(1200,max(1,cfg['session_deadline_epoch']-time.time()-cfg.get('export_reserve_s',900))))
        atomic_write_json(out/'preflight.json',{**old,'reused_from':str(p),'runtime':current})
        return {**fixed,'batch_estimate_s':old['batch_estimate_s'],'preflight_sha256':digest(old['llm'])}
    end=min(time.time()+1200,cfg['session_deadline_epoch']-cfg.get('export_reserve_s',900))
    capacities=cfg.get('calibration_candidates') or ([1,2,4] if cfg['llm']['backend']=='vllm' else [1,2,4,8])
    records=[{'trials':[]} for _ in gpus]
    for capacity in capacities:
        # Reserve a fresh-process confirmation before the global calibration deadline.
        if time.time()+90>=end:break
        calibration=dict(cfg,calibration_candidates=[capacity],calibration_deadline_epoch=end)
        _spawn(calibration,python,lib_root,gpus,timeout_s=max(1,end-time.time()-60))
        trials=[json.loads((out/f'calibration.shard{i}.json').read_text()) for i in range(len(gpus))]
        for result,trial in zip(records,trials):result['trials'].extend(trial['trials'])
        if any(not trial['trials'] or not all(t.get('ok') for t in trial['trials']) for trial in trials):break
    calibration=dict(cfg,calibration_deadline_epoch=end)
    capacity=choose_serving(records);fixed=dict(cfg,llm=with_capacity(cfg['llm'],capacity),admission_wave_size=capacity)
    # Reload a fresh worker for a short verification of the selected config, including after an OOM trial.
    remaining=min(calibration['calibration_deadline_epoch']-time.time(),cfg['session_deadline_epoch']-time.time()-cfg.get('export_reserve_s',900))
    if remaining<=0:raise RuntimeError('calibration budget exhausted before verification')
    _spawn(fixed,python,lib_root,gpus,action='verify',timeout_s=remaining)
    estimate=max(t['workload_s'] for r in records for t in r['trials'] if t.get('ok') and t['capacity']==capacity)*1.5
    report={'schema':'serving-preflight-v1','compatibility_key':key,'capacity':capacity,'llm':fixed['llm'],
            'batch_estimate_s':estimate,'runtime':current,'trials':records,'worker_python':python,
            'executor_python':cfg.get('executor_python'),'wheels_sha256':cfg.get('wheels_sha256')}
    atomic_write_json(out/'preflight.json',report)
    return {**fixed,'batch_estimate_s':estimate,'preflight_sha256':digest(fixed['llm'])}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--action',default='calibrate')
    args=ap.parse_args();cfg=json.loads(Path(args.config).read_text())
    if args.action=='calibrate':calibrate(cfg,args.shard)
    else:
        from .llm import make_llm
        from .experiments import smoke_workload
        llm=make_llm(cfg['llm']);smoke_workload(llm,cfg,cfg['admission_wave_size'],short=True)

if __name__=='__main__':main()
