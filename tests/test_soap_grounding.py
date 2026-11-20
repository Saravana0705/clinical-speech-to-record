"""Offline tests; uses the downloaded COMPLETE baseline ZIP, no model calls."""
from pathlib import Path
from zipfile import ZipFile
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import contextlib
import copy
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('grounding_test',ROOT/'src/run_soap_grounding_experiment.py')
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
BASELINE=Path.home()/'Downloads/soap_devexpand_v3_results_COMPLETE.zip'


class GroundingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.repo=self.root/'repo'
        for rel in x.CODE_FILES:
            dst=self.repo/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy(ROOT/rel,dst)
        (self.repo/'private_notes.txt').write_text('Not model input')
        subprocess.run(['git','init','-q',str(self.repo)],check=True)
        subprocess.run(['git','-C',str(self.repo),'add','.'],check=True)
        subprocess.run(['git','-C',str(self.repo),'-c','user.name=Offline Test','-c','user.email=test@example.invalid','-c','commit.gpgsign=false','commit','-qm','Fixture'],check=True)
        self.archive=self.root/'kaggle_soap_grounding_v1_bundle.zip'
        with contextlib.redirect_stdout(io.StringIO()):x.export_bundle(self.repo,BASELINE,self.archive)
        self.bundle=self.root/'bundle'
        with ZipFile(self.archive) as z:z.extractall(self.bundle)
        self.work=self.root/'results';self.chats=[];self.gpu=True

    def api(self,route,payload=None,timeout=60):
        if route=='/api/version':return dict(version=x.EXPECTED_OLLAMA)
        if route=='/api/tags':return dict(models=[dict(name='qwen2.5:14b',digest=x.EXPECTED_DIGEST,details=dict(quantization_level='Q4_K_M'))])
        if route=='/api/ps':return dict(models=[dict(digest=x.EXPECTED_DIGEST,size_vram=1 if self.gpu else 0)])
        if route=='/api/generate':return dict(done=True)
        if route=='/api/chat':
            self.chats.append(copy.deepcopy(payload))
            ids=re.findall(r'^\[([^\]]+)\]',payload['messages'][1]['content'],re.M)
            candidate={s:[] for s in ['subjective','objective','assessment','plan','review_flags']}
            candidate['subjective']=[dict(text='Mock output; not assessed for meaning.',evidence_ids=[ids[0]],source_uncertain=False)]
            return dict(done=True,done_reason='stop',prompt_eval_count=100,eval_count=100,message=dict(content=json.dumps(candidate)))
        raise AssertionError(route)

    def run_all(self):
        with patch.object(x.base,'api',side_effect=self.api),patch('subprocess.check_output',return_value='Mock GPU'),contextlib.redirect_stdout(io.StringIO()):
            for job in x.JOBS:x.run_case(self.bundle,self.work,*job)
            return x.finalize(self.bundle,self.work)

    def test_export_scope_checksums_and_tampering(self):
        m=x.verify_bundle(self.bundle)
        self.assertEqual(len(m['jobs']),4);self.assertEqual(len(m['files']),11)
        self.assertFalse((self.bundle/'private_notes.txt').exists())
        self.assertFalse(any('checklist' in f for f in m['files']))
        p=self.bundle/'prompts/soap_grounding_system_v1.txt';p.write_text('changed')
        with self.assertRaisesRegex(ValueError,'checksum'):x.verify_bundle(self.bundle)

    def test_export_existing_dirty_and_wrong_baseline_blocked(self):
        with self.assertRaises(FileExistsError):x.export_bundle(self.repo,BASELINE,self.archive)
        wrong=self.root/'wrong.zip';wrong.write_bytes(b'not the checked source')
        with self.assertRaisesRegex(ValueError,'Baseline ZIP'):x.export_bundle(self.repo,wrong,self.root/'new.zip')
        (self.repo/'private_notes.txt').write_text('dirty')
        with self.assertRaisesRegex(ValueError,'Commit pending'):x.export_bundle(self.repo,BASELINE,self.root/'new.zip')

    def test_revised_request_preserves_controls_and_uses_fresh_control(self):
        case,cond=x.PAIRS[0]
        original=x.base.read(self.bundle/x.baseline_path(case,cond,'request.json'))
        self.assertEqual(x.build_request(self.bundle,self.work,case,cond,'control'),original)
        with self.assertRaises(FileNotFoundError):x.build_request(self.bundle,self.work,case,cond,'revision')
        with patch.object(x.base,'api',side_effect=self.api),patch('subprocess.check_output',return_value='Mock GPU'),contextlib.redirect_stdout(io.StringIO()):x.run_case(self.bundle,self.work,case,cond,'control')
        revised=x.build_request(self.bundle,self.work,case,cond,'revision')
        self.assertEqual(revised['format'],original['format']);self.assertEqual(revised['options'],original['options'])
        self.assertIn(original['messages'][1]['content'],revised['messages'][1]['content'])
        self.assertIn('Mock output; not assessed for meaning.',revised['messages'][1]['content'])
        self.assertNotIn(x.base.read(self.bundle/x.baseline_path(case,cond,'soap_candidate.json'))['subjective'][0]['text'],revised['messages'][1]['content'].split('UNVERIFIED DRAFT')[1])

    def test_four_calls_and_audit_complete_archive(self):
        archive=self.run_all();self.assertEqual(len(self.chats),4)
        with ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            m=json.loads(z.read('completion_manifest.json'))
            self.assertEqual(m['validated_jobs'],4)
            self.assertFalse(m['revision_is_independent_adjudication'])
            audits=[n for n in z.namelist() if n.endswith('change_audit.json')]
            self.assertEqual(len(audits),2)
            self.assertTrue(all(json.loads(z.read(n))['meaning_verified'] is False for n in audits))
        with self.assertRaises(FileExistsError):x.run_case(self.bundle,self.work,*x.JOBS[0])

    def test_finalization_rejects_missing_or_changed_controls(self):
        with self.assertRaises(FileNotFoundError):x.finalize(self.bundle,self.work)
        self.run_all()
        folder=x.output_folder(self.work,*x.JOBS[0]);req=x.base.read(folder/'request.json')
        req['options']['temperature']=0.5;x.base.save(folder/'request.json',req)
        with self.assertRaisesRegex(ValueError,'Request'):x.finalize(self.bundle,self.work)

    def test_cpu_fallback_blocked(self):
        self.gpu=False
        with patch.object(x.base,'api',side_effect=self.api),patch('subprocess.check_output',return_value='Mock GPU'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'GPU residency'):x.run_case(self.bundle,self.work,*x.JOBS[0])
        self.assertEqual(self.chats,[])

    def test_notebook_cells_execute_in_order_and_close_logs(self):
        nb=json.loads((ROOT/'notebooks/Kaggle_SOAP_Grounding_V1.ipynb').read_text())
        cells=[c['source'] for c in nb['cells'] if c['cell_type']=='code'];ns={}
        def close_log():
            if ns.get('server_log') is not None:ns['server_log'].close()
        self.addCleanup(close_log)
        first=cells[0].replace("Path('/kaggle/input')",f'Path({str(self.bundle)!r})')
        first=first.replace("Path('/kaggle/working/soap_grounding_v1_bundle')",f'Path({str(self.root/"nb_bundle")!r})')
        first=first.replace("Path('/kaggle/working/soap_grounding_v1_results')",f'Path({str(self.root/"nb_results")!r})')
        def fake_run(*args,**kwargs):return subprocess.CompletedProcess(args[0],0)
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(first,'setup','exec'),ns)
        with patch('subprocess.check_output',return_value='Mock GPU'),patch('subprocess.run',side_effect=fake_run),patch('shutil.disk_usage',return_value=SimpleNamespace(free=30*2**30)),contextlib.redirect_stdout(io.StringIO()):exec(compile(cells[1],'preflight','exec'),ns)
        module=ns['runner'];server_seen=[False]
        def api(route,payload=None,timeout=60):
            if route=='/api/version' and not server_seen[0]:
                server_seen[0]=True;raise OSError('No server before startup')
            return self.api(route,payload,timeout)
        class Process:
            def poll(self):return None
        with patch.object(module.base,'api',side_effect=api),patch('subprocess.check_output',return_value='Mock GPU'),patch('subprocess.run',side_effect=fake_run),patch('subprocess.Popen',return_value=Process()),patch('shutil.which',return_value='/usr/bin/zstd'),patch('urllib.request.urlopen',return_value=io.BytesIO(b'# mock installer')),contextlib.redirect_stdout(io.StringIO()):
            for i,cell in enumerate(cells[2:],2):exec(compile(cell,f'cell{i}','exec'),ns)
        close_log();self.assertTrue(ns['server_log'].closed);self.assertEqual(len(self.chats),4)
        with ZipFile(ns['final_archive']) as z:self.assertEqual(json.loads(z.read('completion_manifest.json'))['validated_jobs'],4)


if __name__=='__main__':
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--baseline-zip',type=Path,default=BASELINE)
    args,rest=p.parse_known_args();BASELINE=args.baseline_zip
    if not BASELINE.is_file():raise SystemExit('Provide the downloaded COMPLETE baseline ZIP using --baseline-zip PATH')
    unittest.main(argv=[sys.argv[0]]+rest)
