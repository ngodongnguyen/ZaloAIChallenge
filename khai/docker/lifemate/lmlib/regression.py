"""CPU tests for the paired-dev and ASR experiments; no model download."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from . import data, asr
from .common import DurableJsonl, atomic_write_json
from .run import inference_row, run_hash

class LifeMateRegression(unittest.TestCase):
    def test_e2e_removes_gold_including_history(self):
        row={'id':'x','audio':'a.wav','audio_text':'GOLD','label':{'tool_calls':[]},'history':[{'role':'user','audio':'h.wav','audio_text':'GOLD_H'},{'role':'assistant','tool_results':[{'ok':True}]}]}
        result=inference_row(row,'e2e')
        self.assertNotIn('GOLD',json.dumps(result))
        self.assertEqual(row['audio_text'],'GOLD')
        self.assertEqual(result['history'][1]['tool_results'],[{'ok':True}])

    def test_resume_identity_excludes_execution_but_keeps_shards(self):
        cfg={'experiment':'x','experiment_id':'x','num_shards':2,'llm':{'revision':'r'},'agent':{'max_steps':8},'execution_id':'one','out_dir':'/a','wallclock_s':10}
        other=dict(cfg,execution_id='two',parent_execution_id='one',out_dir='/b',wallclock_s=20)
        self.assertEqual(run_hash(cfg),run_hash(other))
        self.assertNotEqual(run_hash(cfg),run_hash(dict(cfg,num_shards=1)))
        self.assertNotEqual(run_hash(cfg),run_hash(dict(cfg,agent={'max_steps':7})))

    def test_audio_manifest_deduplicates_and_rejects_conflicting_gold(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'a.wav').write_bytes(b'a');(p/'h.wav').write_bytes(b'h')
            rows=[{'id':'x','audio':'a.wav','audio_text':'a','history':[{'role':'user','audio':'h.wav','audio_text':'h'},{'role':'user','audio':'a.wav','audio_text':'a'}]}]
            m=data.prepare_audio_manifest(rows,['x'],p)
            self.assertEqual(m['audio_ids'],['a.wav','h.wav'])
            self.assertEqual(len(m['episode_roles']['a.wav']),2)
            rows[0]['history'][1]['audio_text']='conflict'
            with self.assertRaises(ValueError):data.prepare_audio_manifest(rows,['x'],p)

    def test_cache_checks_history_and_content_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            expected={'schema':'asr_cache_v1','content_key':'key','audio_manifest_sha256':'audio','backend':'phowhisper'}
            atomic_write_json(Path(td)/'cache_manifest.json',expected)
            w=DurableJsonl(Path(td)/'transcripts.shard0.jsonl','key')
            w.append({'id':'a','status':'completed','text':''});w.close()
            self.assertEqual(asr.load_verified_transcripts(td,expected,['a']),{'a':''})
            with self.assertRaises(ValueError):asr.load_verified_transcripts(td,expected,['a','history'])
            with self.assertRaises(ValueError):asr.load_verified_transcripts(td,dict(expected,content_key='other'),['a'])

    def test_corpus_wer_counts_insertions_and_empty_denominator(self):
        r=asr.score_pairs([('a b','a'),('c d e f','c d e f')])
        self.assertAlmostEqual(r['wer'],1/6)
        self.assertEqual(r['word_edits'],1)
        self.assertEqual(r['gold_words'],6)
        self.assertIsNone(asr.score_pairs([('','insert')])['wer'])

    def test_cache_key_ignores_execution_and_driver(self):
        m={'audio_manifest_sha256':'a'};cfg={'backend':'phowhisper','revision':'r','execution_id':'one'}
        key=asr.asr_cache_key(m,cfg,{'read_wave':'w','decode':'d'})
        self.assertEqual(key,asr.asr_cache_key(m,dict(cfg,execution_id='two',out_dir='/b'),{'read_wave':'w','decode':'d'}))
        self.assertNotEqual(key,asr.asr_cache_key(m,dict(cfg,revision='s'),{'read_wave':'w','decode':'d'}))

    def test_asr_comparison_requires_both_complete_and_same_audio(self):
        from .asr_compare import compare_asr
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a=root/'control';b=root/'candidate';a.mkdir();b.mkdir()
            manifest={'audio_ids':['a'],'audio_manifest_sha256':'audio','episode_roles':{'a':[{'role':'final','episode_id':'x'}]}}
            atomic_write_json(root/'manifest.json',manifest)
            from .experiments import _backend
            for folder,name,text in [(a,'phowhisper','a b'),(b,'gipformer','a')]:
                header=asr.cache_expectation(manifest,_backend(name))
                atomic_write_json(folder/'cache_manifest.json',header)
                w=DurableJsonl(folder/'transcripts.shard0.jsonl',header['content_key'],header);w.append({'id':'a','status':'completed','text':text});w.close()
            atomic_write_json(a/'phase_timing.json',{'current_inference_s':3.0,'reused':False})
            r=compare_asr(a,b,root/'manifest.json',gold={'a':'a b'})
            self.assertTrue(r['comparison_complete']);self.assertEqual(r['delta_wer'],.5)
            self.assertIsNone(r['timing']['phowhisper']['current_inference_s'])
            self.assertEqual(r['timing']['phowhisper']['source_phase_timing']['current_inference_s'],3.0)
            saved=json.loads((a/'cache_manifest.json').read_text())
            atomic_write_json(a/'cache_manifest.json',dict(saved,revision='wrong-revision'))
            with self.assertRaises(ValueError):compare_asr(a,b,root/'manifest.json',gold={'a':'a b'})
            atomic_write_json(a/'cache_manifest.json',saved)
            (b/'transcripts.shard0.jsonl').unlink()
            r=compare_asr(a,b,root/'manifest.json',gold={'a':'a b'})
            self.assertFalse(r['comparison_complete']);self.assertNotIn('delta_wer',r)

    def test_pair_comparison_checks_common_fingerprint_and_ids(self):
        from .compare import compare_paired
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);atomic_write_json(root/'manifest.json',{'selected_ids':['a','b']})
            for name,scores in [('diagnostic',[1,0]),('e2e',[0,1])]:
                d=root/name;d.mkdir()
                atomic_write_json(d/'comparison_contract.json',{'schema':'lm-paired-v1','common':'same','treatment':name})
                atomic_write_json(d/'merge_report.json',{'baseline_complete':True})
                (d/'per_id_scores.jsonl').write_text(''.join(json.dumps({'id':i,'score':v,'pending':False})+'\n' for i,v in zip(['a','b'],scores)))
            r=compare_paired(root/'diagnostic',root/'e2e',root/'manifest.json')
            self.assertEqual(r['mean_delta'],0);self.assertEqual(r['improved'],1);self.assertEqual(r['worsened'],1)
            atomic_write_json(root/'e2e'/'comparison_contract.json',{'schema':'lm-paired-v1','common':'changed','treatment':'e2e'})
            with self.assertRaises(ValueError):compare_paired(root/'diagnostic',root/'e2e',root/'manifest.json')

    def test_preflight_chooses_only_common_verified_config(self):
        from .preflight import choose_serving
        records=[{'trials':[{'capacity':1,'ok':True,'workload_s':10},{'capacity':2,'ok':True,'workload_s':9.8}]},
                 {'trials':[{'capacity':1,'ok':True,'workload_s':10},{'capacity':2,'ok':False,'workload_s':None}]}]
        self.assertEqual(choose_serving(records),1)
        records[1]['trials'][0]['ok']=False
        with self.assertRaises(RuntimeError):choose_serving(records)

    def test_paired_driver_runs_real_cache_worker_merge_and_comparison(self):
        from unittest.mock import patch
        import numpy as np
        import soundfile as sf
        from .experiments import preset,run_dev
        from .run import work
        from .llm import MockLLM
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);sd=root/'train';sd.mkdir();rows=[]
            for i in range(40):
                audio=f'a{i}.wav';sf.write(sd/audio,np.zeros(160,dtype='float32'),16000)
                rows.append({'id':str(i),'audio':audio,'audio_text':'câu riêng '+chr(97+i//26)+chr(97+i%26),
                             'history':[],'context':{'installed_apps':{}},'label':{'tool_calls':[]}})
            (sd/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            (sd/'train_tools_catalog.json').write_text(json.dumps({'apps':[]}))
            (sd/'zaic_tools.py').write_text("import hashlib\nclass ToolEnv:\n def __init__(self,*a,**k):self.allowed=[]\n def get_tool_calls(self):return []\n def get_state_hash(self):return hashlib.sha256(b'[]').hexdigest()\ndef schema_validate(*a):return []\n")
            class ASR:
                def transcribe(self,waves):return ['fixture ASR' for w in waves]
            def asr_launch(path,cfg,gpus,lib):
                return [0 if asr.work(cfg,i,ASR()) is not None else 1 for i in range(2)]
            def agent_launch(path,cfg,gpus,lib,python=None):
                return [0 if work(cfg,i,MockLLM(lambda c:'{"done":true}')) is not None else 1 for i in range(2)]
            cfg=preset({'llm':{},'agent':{},'batch_size':32,'cpu_threads':1},'paired_dev');cfg['out_dir']=str(root/'out')
            with patch('lmlib.asr.launch',asr_launch),patch('lmlib.run.launch',agent_launch),patch('lmlib.preflight.prepare_serving',lambda cfg,*a:dict(cfg,admission_wave_size=1)):
                report=run_dev(cfg,sd,Path(__file__).parent.parent,[0,1],__import__('sys').executable)
            self.assertTrue(report['comparison_complete']);self.assertEqual(report['mean_delta'],0)
            self.assertTrue((root/'out'/'diagnostic'/'submission.jsonl').is_file())

    def test_empty_dev_manifest_is_not_a_complete_experiment(self):
        with self.assertRaises(ValueError):data.prepare_dev_run({'subset':'dev_seen'},[])

    def test_resume_hash_binds_asr_content_not_source_execution(self):
        cfg={'experiment':'x','asr_expectation':{'content_key':'audio-v1','source_execution':'one'}}
        self.assertNotEqual(run_hash(cfg),run_hash({'experiment':'x','asr_expectation':{'content_key':'audio-v2'}}))
        self.assertEqual(run_hash(cfg),run_hash({'experiment':'x','asr_expectation':{'content_key':'audio-v1','source_execution':'two'}}))

    def test_expired_session_does_not_load_agent_model(self):
        from unittest.mock import patch
        from .run import work
        import time
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);sd=root/'train';sd.mkdir()
            row={'id':'x','audio':'a.wav','audio_text':'text','history':[],'context':{'installed_apps':{}},'label':{'tool_calls':[]}}
            (sd/'train.jsonl').write_text(json.dumps(row)+'\n');(sd/'train_tools_catalog.json').write_text(json.dumps({'apps':[]}))
            (sd/'zaic_tools.py').write_text('class ToolEnv:pass')
            cfg={'mode':'diagnostic','split':'train','split_dir':str(sd),'subset':'all','out_dir':str(root/'out'),
                 'num_shards':1,'experiment':'deadline-test','llm':{},'session_deadline_epoch':time.time()-1,'export_reserve_s':900}
            with patch('lmlib.llm.make_llm',side_effect=AssertionError('model loaded after deadline')):
                report=work(cfg,0)
            self.assertEqual(report['completed_now'],0)

    def test_fuzzy_multiset_matching_is_order_independent(self):
        from .scorer import count_matches
        call=lambda text:{'name':'x.write','arguments':{'text':text}}
        pred=[call('a b c'),call('a b')];gold=[call('a b'),call('a c')]
        self.assertEqual(count_matches(pred,gold,lambda name:{'text'}),2)

    def test_llm_preserves_legacy_scheduler_defaults_and_forwards_strict_capacity(self):
        import types
        import sys
        from unittest.mock import patch
        from .llm import VLLM
        class Engine:
            def __init__(self,**kwargs):self.kwargs=kwargs
            def get_tokenizer(self):return object()
        module=types.SimpleNamespace(LLM=Engine,SamplingParams=object)
        with patch.dict(sys.modules,{'vllm':module}):
            legacy=VLLM(model='fixture')
            self.assertNotIn('max_num_seqs',legacy.llm.kwargs)
            strict=VLLM(model='fixture',max_num_seqs=2,max_num_batched_tokens=4096,enable_chunked_prefill=True)
            self.assertEqual(strict.llm.kwargs['max_num_seqs'],2)

    def test_parent_stops_worker_before_export_reserve(self):
        import subprocess,sys,time
        from .common import wait_workers
        with tempfile.TemporaryDirectory() as td:
            log=open(Path(td)/'log','w')
            process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],stdout=log,start_new_session=True)
            result=wait_workers([(process,log)],{'session_deadline_epoch':time.time()+.2,'export_reserve_s':0})
            self.assertEqual(result,[124]);self.assertIsNotNone(process.poll())

    def test_resume_restores_checkpoints_without_overwriting_new_environment(self):
        from .provenance import restore_outputs
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);old=root/'old';new=root/'new';old.mkdir();new.mkdir()
            atomic_write_json(old/'environment.json',{'path':'old-mount'})
            atomic_write_json(new/'environment.json',{'path':'new-mount'})
            (old/'preds.shard0.jsonl').write_text('checkpoint')
            restore_outputs([old],new)
            self.assertEqual(json.loads((new/'environment.json').read_text())['path'],'new-mount')
            self.assertEqual((new/'preds.shard0.jsonl').read_text(),'checkpoint')

if __name__=='__main__':unittest.main()
