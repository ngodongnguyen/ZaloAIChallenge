"""Compare complete ASR artifacts on exactly the same audio manifest."""
from __future__ import annotations
import json
from pathlib import Path
from .asr import load_verified_transcripts,score_pairs
from .common import atomic_write_json,atomic_write_text,dumps


def compare_asr(control_dir,candidate_dir,manifest_path,gold=None,current_execution_id=None):
    manifest=json.loads(Path(manifest_path).read_text());ids=manifest['audio_ids']
    result={'comparison_complete':False,'baseline_complete':False,'n':len(ids),'delta_direction':'gipformer minus PhoWhisper'}
    folders=[Path(control_dir),Path(candidate_dir)];headers=[];texts=[]
    for d in folders:
        p=d/'cache_manifest.json'
        if not p.exists():
            result['waiting_for']=str(d);atomic_write_json(folders[1].parent/'asr_comparison.json',result);return result
        h=json.loads(p.read_text())
        if h.get('schema')!='asr_cache_v1' or h.get('audio_manifest_sha256')!=manifest['audio_manifest_sha256']:
            raise ValueError('ASR input/manifest provenance differs')
        from .asr import cache_expectation
        from .experiments import _backend
        if h.get('backend') not in ('phowhisper','gipformer'):raise ValueError('unknown ASR treatment')
        expected=cache_expectation(manifest,_backend(h['backend']))
        for field in ('model','revision','decoding','component_hashes','content_key'):
            if h.get(field)!=expected.get(field):raise ValueError(f'ASR pinned configuration differs: {field}')
        headers.append(h);texts.append(load_verified_transcripts(d,expected,ids,allow_partial=True))
    if headers[0].get('backend')!='phowhisper' or headers[1].get('backend')!='gipformer':raise ValueError('wrong ASR treatment')
    if headers[0].get('preprocess')!=headers[1].get('preprocess'):raise ValueError('ASR preprocessing differs')
    for component in ('read_wave','audio_selection'):
        if headers[0].get('component_hashes',{}).get(component)!=headers[1].get('component_hashes',{}).get(component):
            raise ValueError('ASR common component differs')
    result['completed']={name:len(t) for name,t in zip(['phowhisper','gipformer'],texts)}
    complete=all(set(t)==set(ids) for t in texts)
    if complete:
        if gold is None or set(ids)-set(gold):raise ValueError('missing reference transcripts')
        metrics=[score_pairs([(gold[i],t[i]) for i in ids]) for t in texts]
        per=[{'id':i,'roles':manifest.get('episode_roles',{}).get(i,[]),'gold':gold[i],
              'phowhisper':texts[0][i],'gipformer':texts[1][i],
              'phowhisper_metrics':score_pairs([(gold[i],texts[0][i])]),'gipformer_metrics':score_pairs([(gold[i],texts[1][i])])} for i in ids]
        result.update(comparison_complete=True,baseline_complete=True,control=metrics[0],candidate=metrics[1],
                      delta_wer=metrics[1]['wer']-metrics[0]['wer'] if all(m['wer'] is not None for m in metrics) else None,
                      delta_cer=metrics[1]['cer']-metrics[0]['cer'] if all(m['cer'] is not None for m in metrics) else None)
        result['timing']={}
        for name,d in zip(['phowhisper','gipformer'],folders):
            p=d/'phase_timing.json'
            source=json.loads(p.read_text()) if p.is_file() else None
            header=headers[0 if name=='phowhisper' else 1]
            current=source.get('current_inference_s') if source and current_execution_id and header.get('source_execution')==current_execution_id else None
            result['timing'][name]={'current_inference_s':current,'source_execution':header.get('source_execution'),'source_phase_timing':source}
        result['by_role']={}
        for role in ('history','final'):
            subset=[i for i in ids if any(r['role'].startswith(role) for r in manifest.get('episode_roles',{}).get(i,[]))]
            result['by_role'][role]={name:score_pairs([(gold[i],t[i]) for i in subset]) for name,t in zip(['phowhisper','gipformer'],texts)}
        atomic_write_text(folders[1].parent/'asr_per_audio.jsonl',''.join(dumps(r)+'\n' for r in per))
    atomic_write_json(folders[1].parent/'asr_comparison.json',result)
    return result
