"""Offline checks using the fourteen already prepared local development inputs.
No Ollama calls, model downloads or changes to the real Git repository.
"""
from pathlib import Path
from zipfile import ZipFile
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import copy
import importlib.util
import io
import json
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('devcomplete_test', ROOT/'src/run_soap_devcomplete.py')
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root/'repo'
        # Copy only the export allowlist, never the user's repository tree.
        for rel in x.allowed_files():
            dst = self.repo/rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT/rel, dst)
        (self.repo/'private_notes.txt').write_text('Not an input')
        (self.repo/'.env').write_text('EXAMPLE_NOT_SECRET=value')
        subprocess.run(['git','init','-q',str(self.repo)],check=True)
        subprocess.run(['git','-C',str(self.repo),'add','.'],check=True)
        subprocess.run(['git','-C',str(self.repo),'-c','user.name=Offline Test',
            '-c','user.email=test@example.invalid','-c','commit.gpgsign=false','commit','-qm','Fixture'],check=True)
        self.archive = self.root/'kaggle_soap_devcomplete_v3_bundle.zip'
        with contextlib.redirect_stdout(io.StringIO()):
            x.export_bundle(self.repo,self.archive)
        self.bundle = self.root/'bundle'
        with ZipFile(self.archive) as z:z.extractall(self.bundle)
        self.work = self.root/'results'
        self.chats = []
        self.gpu = True

    def api(self,route,payload=None,timeout=60):
        if route=='/api/version':return dict(version=x.EXPECTED_OLLAMA)
        if route=='/api/tags':return dict(models=[dict(name='qwen2.5:14b',digest=x.EXPECTED_DIGEST,details=dict(quantization_level='Q4_K_M'))])
        if route=='/api/generate':return dict(done=True)
        if route=='/api/ps':return dict(models=[dict(digest=x.EXPECTED_DIGEST,size_vram=1 if self.gpu else 0)])
        if route=='/api/chat':
            self.chats.append(copy.deepcopy(payload))
            unit_id=re.findall(r'^\[([^\]]+)\]',payload['messages'][1]['content'],re.M)[0]
            candidate={s:[] for s in ['subjective','objective','assessment','plan','review_flags']}
            candidate['subjective']=[dict(text='Mock output; meaning not assessed.',evidence_ids=[unit_id],source_uncertain=False)]
            return dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=100,message=dict(content=json.dumps(candidate)))
        raise AssertionError(route)

    def all_runs(self):
        with patch.object(x.base,'api',side_effect=self.api),patch('subprocess.check_output',return_value='Mock GPU'),contextlib.redirect_stdout(io.StringIO()):
            for case,condition in x.JOBS:x.run_case(self.bundle,self.work,case,condition)
            return x.finalize(self.bundle,self.work)

    def test_export_allowlist_and_input_integrity(self):
        m=x.verify_bundle(self.bundle)
        self.assertEqual(len(m['jobs']),14)
        self.assertEqual(len(m['files']),19)
        self.assertFalse((self.bundle/'private_notes.txt').exists())
        self.assertFalse((self.bundle/'.env').exists())
        self.assertFalse(any('checklist' in rel for rel in m['files']))
        p=self.bundle/x.input_path(*x.JOBS[0]);p.write_text('{}')
        with self.assertRaisesRegex(ValueError,'checksum'):x.verify_bundle(self.bundle)

    def test_v3_and_schema_cannot_drift(self):
        p=self.bundle/'prompts/soap_system_v3.txt'
        p.write_text(p.read_text()+'Changed prompt.\n')
        with self.assertRaisesRegex(ValueError,'prompt'):x.check_sources(self.bundle)

    def test_dirty_and_existing_export_refused(self):
        with self.assertRaises(FileExistsError):x.export_bundle(self.repo,self.archive)
        (self.repo/'private_notes.txt').write_text('uncommitted')
        with self.assertRaisesRegex(ValueError,'Commit pending'):x.export_bundle(self.repo,self.root/'new.zip')

    def test_request_controls_and_condition_separation(self):
        requests=[]
        for case,condition in x.JOBS:
            source=x.base.read(self.bundle/x.input_path(case,condition))
            req=x.build_request(self.bundle,source)
            self.assertEqual(req['options'],dict(temperature=0,seed=20261013,num_ctx=16384,num_predict=3072,num_thread=4))
            self.assertEqual(req['model'],'qwen2.5:14b')
            self.assertFalse(req['stream'])
            self.assertEqual(req['messages'][1]['content'],x.base.input_message(source))
            requests.append(req)
        self.assertTrue(all(r['messages'][0]==requests[0]['messages'][0] for r in requests))
        self.assertNotEqual(requests[0]['messages'][1],requests[1]['messages'][1])

    def test_fourteen_jobs_complete_archive_and_overwrite_protection(self):
        archive=self.all_runs()
        self.assertEqual(len(self.chats),14)
        with ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            m=json.loads(z.read('completion_manifest.json'))
            self.assertEqual(m['validated_jobs'],14)
            self.assertEqual(m['factual_correctness'],'Not assessed')
        with self.assertRaises(FileExistsError):x.run_case(self.bundle,self.work,*x.JOBS[0])

    def test_finalization_detects_missing_and_tampered_run(self):
        with self.assertRaises(FileNotFoundError):x.finalize(self.bundle,self.work)
        self.all_runs()
        folder=x.output_folder(self.work,*x.JOBS[0])
        req=x.base.read(folder/'request.json');req['options']['temperature']=0.8
        x.base.save(folder/'request.json',req)
        with self.assertRaisesRegex(ValueError,'Request'):x.finalize(self.bundle,self.work)

    def test_no_cpu_fallback_and_no_unlisted_case(self):
        with self.assertRaisesRegex(ValueError,'Job'):x.run_case(self.bundle,self.work,'reserved_case','asr')
        self.gpu=False
        with patch.object(x.base,'api',side_effect=self.api),patch('subprocess.check_output',return_value='Mock GPU'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'GPU residency'):x.run_case(self.bundle,self.work,*x.JOBS[0])
        self.assertEqual(self.chats,[])

    def test_truncated_context_and_unknown_citations_rejected(self):
        candidate={s:[] for s in ['subjective','objective','assessment','plan','review_flags']}
        candidate['subjective']=[dict(text='Mock statement.',evidence_ids=['not_a_source_id'],source_uncertain=False)]
        response=dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=100,message=dict(content=json.dumps(candidate)))
        schema=x.base.read(self.bundle/'configs/soap_schema_v2.json')
        _,issues=x.base.validate_response(response,schema,{'allowed_id'},x.OPTIONS)
        self.assertTrue(any('Unknown citation' in issue for issue in issues))
        response['done_reason']='length';response['prompt_eval_count']=x.OPTIONS['num_ctx']
        _,issues=x.base.validate_response(response,schema,{'allowed_id'},x.OPTIONS)
        self.assertIn('Incomplete or truncated response',issues)
        self.assertIn('Possible context saturation',issues)

    def test_notebook_all_cells_in_fresh_namespace(self):
        nb=json.loads((ROOT/'notebooks/Kaggle_SOAP_DevComplete_V3.ipynb').read_text())
        cells=[c['source'] for c in nb['cells'] if c['cell_type']=='code']
        ns={}
        def close_log():
            stream=ns.get('server_log')
            if stream is not None:stream.close()
        self.addCleanup(close_log)
        first=cells[0].replace("Path('/kaggle/input')",f'Path({str(self.bundle)!r})')
        first=first.replace("Path('/kaggle/working/soap_devcomplete_v3_bundle')",f'Path({str(self.root/"nb_bundle")!r})')
        first=first.replace("Path('/kaggle/working/soap_devcomplete_v3_results')",f'Path({str(self.root/"nb_results")!r})')
        def fake_run(*args,**kwargs):return subprocess.CompletedProcess(args[0],0)
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(first,'setup','exec'),ns)
        with patch('subprocess.check_output',return_value='Mock GPU'),patch('subprocess.run',side_effect=fake_run),patch('shutil.disk_usage',return_value=SimpleNamespace(free=30*2**30)),contextlib.redirect_stdout(io.StringIO()):
            exec(compile(cells[1],'preflight','exec'),ns)
        module=ns['runner'];server_seen=[False]
        def api(route,payload=None,timeout=60):
            if route=='/api/version' and not server_seen[0]:
                server_seen[0]=True
                raise OSError('No server before notebook startup')
            return self.api(route,payload,timeout)
        class Process:
            def poll(self):return None
        with patch.object(module.base,'api',side_effect=api),patch('subprocess.check_output',return_value='Mock GPU'),patch('subprocess.run',side_effect=fake_run),patch('subprocess.Popen',return_value=Process()),patch('shutil.which',return_value='/usr/bin/zstd'),patch('urllib.request.urlopen',return_value=io.BytesIO(b'# mock installer')),contextlib.redirect_stdout(io.StringIO()):
            for i,cell in enumerate(cells[2:],2):exec(compile(cell,f'cell{i}','exec'),ns)
        close_log()
        self.assertTrue(ns['server_log'].closed)
        self.assertEqual(len(self.chats),14)
        with ZipFile(ns['final_archive']) as z:
            self.assertEqual(json.loads(z.read('completion_manifest.json'))['validated_jobs'],14)


if __name__=='__main__':unittest.main()
