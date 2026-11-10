"""Two dev presets over the existing LifeMate notebook. Legacy public/SFT stay separate."""
from __future__ import annotations
import copy
import json
import sys
import time
from pathlib import Path
from .common import atomic_write_json,load_jsonl,sha256_file
from .data import load_rows,prepare_dev_run,prepare_audio_manifest
from .provenance import digest,freeze_json,package_hash,restore_outputs
from .models import MODELS


def preset(base,name):
    cfg=copy.deepcopy(base)
    cfg.update(preset=name,strict_dev=True,split='train',subset='dev_seen',limit=None,manifest_seed=2026,
               session_wallclock_s=14400,wallclock_s=14400,export_reserve_s=900,num_shards=2,
               asr_s_per_sample=0,calibration_candidates=[1,2,4],preflight_dirs=[],control_dir=None,
               asr_cache_dirs=[],asr_inline=True)
    cfg['agent'].update(max_steps=8,max_new_tokens=256,max_invalid=2,sample_budget_s=30.,result_chars=1500,budget_mode='wall')
    cfg['llm'].update(model='Qwen/Qwen3-4B-Instruct-2507',revision=MODELS['Qwen/Qwen3-4B-Instruct-2507']['sha'],
                      dtype='half',load_in_4bit=False,enable_thinking=False,max_model_len=16384,seed=0)
    if name=='paired_dev':cfg.update(experiment='lm-B-001-baseline-paired-dev',mode='diagnostic',out_dir='/kaggle/working/lm_baseline')
    elif name=='asr_backend_dev':cfg.update(experiment='lm-A-003-asr-backend-dev',mode='asr_only',out_dir='/kaggle/working/lm_asr_compare')
    else:raise ValueError(name)
    cfg.update(experiment_id=cfg['experiment'],execution_id=cfg['experiment'],parent_execution_id=None)
    return cfg


def _backend(name):
    model='vinai/PhoWhisper-medium' if name=='phowhisper' else 'g-group-ai-lab/gipformer-68M-rnnt'
    cfg={'backend':name,'model':model,'revision':MODELS[model]['sha'],'batch_size':16}
    if name=='gipformer':
        cfg.update(int8=False,num_threads=1,file_hashes={f['rfilename']:f['lfs']['sha256'] for f in MODELS[model]['files'] if f.get('lfs') and f['rfilename'] in ('encoder.onnx','decoder.onnx','joiner.onnx')})
    return cfg


def smoke_workload(llm,cfg,capacity,short=False):
    from .agent import Catalog,AgentConfig,Episode,run_episodes
    from .asr import gold_texts
    from .run import import_zaic,inference_row
    sd=Path(cfg['split_dir']);rows=load_rows(sd);manifest=prepare_dev_run(dict(cfg,subset='train_fit'),rows)
    ids=set(sorted(manifest['ids']['train_fit'])[:(2 if short else 32)])
    chosen=[r for r in rows if r['id'] in ids]
    if not chosen:raise RuntimeError('no train_fit smoke episodes')
    texts=gold_texts(chosen);zt=import_zaic(sd)
    catalog=Catalog(json.loads((sd/f'{sd.name}_tools_catalog.json').read_text()))
    reasons={};start=time.time()
    for begin in range(0,len(chosen),capacity):
        episodes=[Episode(inference_row(r,'diagnostic'),texts[r['audio']],zt.ToolEnv(sd.name,r['id'],root=sd.parent),time.time()) for r in chosen[begin:begin+capacity]]
        run_episodes(episodes,llm,catalog,texts,AgentConfig(**cfg['agent']))
        for e in episodes:reasons[e.finished]=reasons.get(e.finished,0)+1
    return {'episodes':len(chosen),'finished':reasons,'wall_s':time.time()-start}


def _asr_phase(cfg,backend,out,audio_manifest,lib_root,gpus):
    from .asr import launch,cache_expectation,load_verified_transcripts
    backend_cfg=_backend(backend);expectation=cache_expectation(audio_manifest,backend_cfg,cfg['execution_id'])
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    phase={**cfg,'asr':backend_cfg,'subset_ids':cfg['selected_ids'],'out_dir':str(root),'cpu_threads':1}
    phase['num_shards']=2
    from .data import audio_paths
    rows=load_rows(Path(cfg['split_dir']))
    training=prepare_dev_run(dict(cfg,subset='train_fit'),rows)
    train_ids=set(sorted(training['ids']['train_fit'])[:16])
    phase['smoke_audio_ids']=sorted({p for r in rows if r['id'] in train_ids for p in audio_paths(r)})[:16]
    if (root/'cache_manifest.json').exists():
        previous=json.loads((root/'cache_manifest.json').read_text())
        if previous['content_key']!=expectation['content_key']:raise ValueError('ASR output belongs to another content key')
        if len(load_verified_transcripts(root,expectation,audio_manifest['audio_ids'],True))==len(audio_manifest['audio_ids']):
            atomic_write_json(root/'phase_timing.json',{'current_inference_s':None,'reused':True,'source':previous})
            return root,expectation
    atomic_write_json(root/'config.json',phase);t=time.time()
    codes=launch(str(root/'config.json'),phase,gpus if backend=='phowhisper' else [],str(lib_root))
    atomic_write_json(root/'phase_timing.json',{'current_inference_s':time.time()-t,'reused':False,'exit_codes':codes,'source_execution':cfg['execution_id']})
    if any(codes):raise RuntimeError(f'ASR worker failed: {codes}; inspect {root}')
    return root,expectation


def run_dev(cfg,split_dir,lib_root,gpus,llm_python,wheels_sha256=None):
    from .asr import cache_expectation,load_verified_transcripts,gold_texts
    from .asr_compare import compare_asr
    from .compare import paired_contract,compare_paired
    from .preflight import prepare_serving
    from .run import launch,merge
    cfg=copy.deepcopy(cfg);out=Path(cfg['out_dir']);out.mkdir(parents=True,exist_ok=True)
    cfg.update(split_dir=str(split_dir),lib_root=str(lib_root),num_shards=2,executor_python=sys.executable,
               code_sha256=package_hash(Path(__file__).parent),wheels_sha256=wheels_sha256)
    cfg.setdefault('session_deadline_epoch',time.time()+cfg['session_wallclock_s'])
    restore_outputs(cfg.get('resume_from_dirs',[]),out)
    rows=load_rows(Path(split_dir));manifest=prepare_dev_run(cfg,rows)
    freeze_json(out/'manifest.json',manifest)
    cfg.update(selected_ids=manifest['selected_ids'],manifest_sha256=manifest['manifest_sha256'],input_sha256=manifest['input_sha256'])
    audio=prepare_audio_manifest(rows,cfg['selected_ids'],split_dir);freeze_json(out/'audio_manifest.json',audio)
    cfg['audio_manifest_sha256']=audio['audio_manifest_sha256']
    cfg['model_manifest']=MODELS
    if cfg['preset']=='asr_backend_dev':
        # Default writer is paired-dev. Candidate can finish independently, with no GPU/LLM load.
        candidate,_=_asr_phase(cfg,'gipformer',out/'gipformer',audio,lib_root,[])
        control=Path(cfg['control_dir']) if cfg.get('control_dir') else out/'phowhisper'
        if cfg.get('run_control_here',False):control,_=_asr_phase(cfg,'phowhisper',control,audio,lib_root,gpus)
        return compare_asr(control,candidate,out/'audio_manifest.json',gold_texts([r for r in rows if r['id'] in set(cfg['selected_ids'])]),current_execution_id=cfg['execution_id'])
    control=Path(cfg['control_dir']) if cfg.get('control_dir') else out/'asr'
    expected=cache_expectation(audio,_backend('phowhisper'),cfg['execution_id'])
    if cfg.get('control_dir'):
        load_verified_transcripts(control,expected,audio['audio_ids'])
        cfg['asr_reused_from']=str(control)
    else:control,expected=_asr_phase(cfg,'phowhisper',control,audio,lib_root,gpus)
    # Partial ASR remains resumable and never falls back to clean history transcripts.
    try:load_verified_transcripts(control,expected,audio['audio_ids'])
    except ValueError as e:
        report={'baseline_complete':False,'stage':'asr_pending','reason':str(e)};atomic_write_json(out/'paired_report.json',report);return report
    cfg['asr_cache_dirs']=[str(control)];cfg['asr_expectation']=expected;cfg['asr_backend']='phowhisper';cfg['asr_content_key']=expected['content_key']
    cfg['llm']['backend']='vllm' if str(llm_python)!=sys.executable else 'hf'
    cfg=prepare_serving(cfg,str(llm_python),str(lib_root),gpus)
    for mode in ('diagnostic','e2e'):
        branch=dict(cfg,mode=mode,out_dir=str(out/mode),subset=cfg['selected_ids'])
        root=Path(branch['out_dir']);root.mkdir(parents=True,exist_ok=True)
        atomic_write_json(root/'comparison_contract.json',paired_contract(branch,manifest))
        atomic_write_json(root/'config.json',branch)
        codes=launch(str(root/'config.json'),branch,gpus,str(lib_root),python=str(llm_python))
        report=merge(branch)
        if any(codes):raise RuntimeError(f'{mode} worker failed: {codes}; partial output retained')
        if not report['baseline_complete']:
            atomic_write_json(out/'paired_report.json',{'baseline_complete':False,'stage':mode,'merge':report})
            return {'baseline_complete':False,'stage':mode,'merge':report}
    return compare_paired(out/'diagnostic',out/'e2e',out/'manifest.json')
