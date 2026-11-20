"""Offline experiment/export and sequential-notebook tests. No GPU/downloads."""
from pathlib import Path
from zipfile import ZipFile
import contextlib
import copy
import importlib.util
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('prompt_under_test', ROOT/'src/run_soap_prompt_experiment.py')
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)
OPTIONS = dict(temperature=0, seed=20261013, num_ctx=16384, num_predict=3072, num_thread=4, num_gpu=0)
ITEM = dict(type='object', additionalProperties=False, required=['text','evidence_ids','source_uncertain'],
    properties=dict(text=dict(type='string', maxLength=160), evidence_ids=dict(type='array',minItems=1,maxItems=2,items=dict(type='string')),source_uncertain=dict(type='boolean')))
SECTIONS = ['subjective','objective','assessment','plan','review_flags']
SCHEMA = dict(type='object',additionalProperties=False,required=SECTIONS,
    properties={s:dict(type='array',items=ITEM) for s in SECTIONS})
CANDIDATE = {s:[] for s in SECTIONS}
CANDIDATE['subjective'] = [dict(text='Reported symptom.', evidence_ids=['t1'],source_uncertain=False)]
RESPONSE = dict(done=True,done_reason='stop',prompt_eval_count=50,eval_count=20,
    message=dict(content=json.dumps(CANDIDATE)))


def fixture(repo):
    for rel in ['src','configs','prompts']:(repo/rel).mkdir(parents=True)
    for name in ['run_soap_kaggle.py','run_soap_prompt_experiment.py']:
        shutil.copy(ROOT/'src'/name, repo/'src'/name)
    shutil.copy(ROOT/'prompts/soap_system_v6.txt',repo/'prompts/soap_system_v6.txt')
    (repo/'prompts/soap_system_v3.txt').write_text('V3 fixture prompt.\n')
    x.base.save(repo/'configs/soap_schema_v2.json',SCHEMA)
    x.base.save(repo/'configs/primock57_split_v1.json',dict(pilot=[c for c,_ in x.base.PLANS],dataset_commit='dataset',evaluation_reserved=['reserved_case']))
    x.base.save(repo/'configs/soap_qwen7b_model_v1.json',dict(digest='seven'))
    for case,tag in x.base.PLANS:
        for condition in ['reference','asr']:
            inp=repo/f'data/processed/soap_inputs_v1_{tag}/{case}/{condition}_input.json'
            source=dict(case_id=case,condition=condition,dataset_commit='dataset',source_sha256='source',
                units=[dict(unit_id='t1',speaker='patient',text='Reported symptom.')])
            x.base.save(inp,source)
            prompt=(repo/'prompts/soap_system_v3.txt').read_text()
            request=dict(model='qwen2.5:7b',messages=[dict(role='system',content=prompt+'\n\nOutput JSON schema:\n'+json.dumps(SCHEMA)),dict(role='user',content=x.base.input_message(source))],format=SCHEMA,options=OPTIONS,stream=False,keep_alive=0)
            folder=repo/f'results/soap/qwen7b_v3_{tag}/{case}/{condition}'
            x.base.save(folder/'request.json',request)
            x.base.save(folder/'run_metadata.json',dict(input_sha256=x.base.sha(inp),prompt_sha256=x.base.sha(repo/'prompts/soap_system_v3.txt'),schema_sha256=x.base.sha(repo/'configs/soap_schema_v2.json'),model=dict(digest='seven'),prompt_version='v3',validation=dict(passed=True)))
    # Deliberately present irrelevant files: the fixed allowlist must exclude them.
    (repo/'private_notes.txt').write_text('not an experiment input')
    (repo/'.env').write_text('EXAMPLE_NOT_SECRET=value')
    subprocess.run(['git','init','-q',str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'add','.'],check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=Offline Test','-c','user.email=test@example.invalid','commit','-qm','Fixture'],check=True)


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.repo=self.root/'repo';fixture(self.repo)
        self.archive=self.root/'kaggle_soap_prompt_v6_bundle.zip'
        with contextlib.redirect_stdout(io.StringIO()):x.export_bundle(self.repo,self.archive)
        self.bundle=self.root/'bundle'
        with ZipFile(self.archive) as z:z.extractall(self.bundle)
        self.work=self.root/'results';self.chats=[];self.gpu=True

    def fake_api(self,route,payload=None,timeout=60):
        if route=='/api/version':return dict(version=x.EXPECTED_OLLAMA)
        if route=='/api/tags':return dict(models=[dict(name='qwen2.5:14b',digest=x.EXPECTED_DIGEST,details=dict(quantization_level='Q4_K_M'))])
        if route=='/api/ps':return dict(models=[dict(digest=x.EXPECTED_DIGEST,size_vram=1 if self.gpu else 0)])
        if route=='/api/generate':return dict(done=True)
        if route=='/api/chat':self.chats.append(copy.deepcopy(payload));return copy.deepcopy(RESPONSE)
        raise AssertionError(route)

    def run_all(self):
        with patch.object(x.base,'api',side_effect=self.fake_api),patch.object(x.base,'gpu_snapshot',return_value='test GPU'),patch('subprocess.check_output',return_value='test GPU'),contextlib.redirect_stdout(io.StringIO()):
            for job in x.JOBS:x.run_case(self.bundle,self.work,*job)
            return x.finalize(self.bundle,self.work)

    def test_export_roundtrip_allowlist_and_prompt_tamper(self):
        original,exp=x.verify_bundle(self.bundle)
        self.assertEqual(len(exp['jobs']),4)
        self.assertEqual(exp['project_commit'],original['project_commit'])
        self.assertFalse((self.bundle/'private_notes.txt').exists())
        self.assertFalse((self.bundle/'.env').exists())
        (self.bundle/'prompts/soap_system_v6.txt').write_text('changed')
        with self.assertRaisesRegex(ValueError,'checksum'):x.verify_bundle(self.bundle)

    def test_export_blocks_dirty_and_existing(self):
        with self.assertRaises(FileExistsError):x.export_bundle(self.repo,self.archive)
        (self.repo/'prompts/soap_system_v6.txt').write_text('uncommitted')
        with self.assertRaisesRegex(ValueError,'Commit pending'):x.export_bundle(self.repo,self.root/'new.zip')

    def test_prompt_only_control(self):
        m,_=x.verify_bundle(self.bundle)
        cpu=x.base.read(self.bundle/m['plans'][0]['cpu_request_path']);original=copy.deepcopy(cpu)
        v3=x.build_request(self.bundle,cpu,'v3');v6=x.build_request(self.bundle,cpu,'v6')
        self.assertEqual(cpu,original)
        self.assertEqual(v3,x.base.build_request(cpu,'14b'))
        self.assertNotEqual(v3['messages'][0],v6['messages'][0])
        v6['messages'][0]=v3['messages'][0]
        self.assertEqual(v3,v6)

    def test_four_runs_final_manifest_and_no_overwrite(self):
        archive=self.run_all()
        self.assertEqual(len(self.chats),4)
        with ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            manifest=json.loads(z.read('completion_manifest.json'))
            self.assertEqual(manifest['validated_jobs'],4)
            self.assertEqual(manifest['factual_correctness'],'Not assessed')
        with self.assertRaises(FileExistsError):x.run_case(self.bundle,self.work,*x.JOBS[0])

    def test_missing_run_and_changed_request_block_complete_zip(self):
        with self.assertRaises(FileNotFoundError):x.finalize(self.bundle,self.work)
        self.run_all()
        folder=x.output_folder(self.work,*x.JOBS[0])
        req=x.base.read(folder/'request.json');req['options']['temperature']=0.5
        x.base.save(folder/'request.json',req)
        with self.assertRaisesRegex(ValueError,'Request'):x.finalize(self.bundle,self.work)

    def test_cpu_fallback_and_truncation_blocked(self):
        self.gpu=False
        with patch.object(x.base,'api',side_effect=self.fake_api),patch('subprocess.check_output',return_value='test GPU'),contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'GPU residency'):x.run_case(self.bundle,self.work,*x.JOBS[0])
        self.assertEqual(self.chats,[])
        self.assertFalse(x.base.read(x.output_folder(self.work,*x.JOBS[0])/'run_metadata.json')['validation']['passed'])
        raw=dict(RESPONSE,done_reason='length')
        self.assertTrue(x.base.validate_response(raw,SCHEMA,{'t1'},OPTIONS)[1])

    def test_full_notebook_cells_in_order_with_mocked_services(self):
        # Execute actual notebook cells in a fresh namespace, including all imports
        # and final ZIP creation. This catches missing names such as ZIP_DEFLATED.
        notebook=json.loads((ROOT/'notebooks/Kaggle_SOAP_Prompt_V6.ipynb').read_text())
        ns={};cells=[c['source'] for c in notebook['cells'] if c['cell_type']=='code']
        # The real notebook keeps this stream open for the live Ollama server.
        # Here the server is mocked: close its stream before TemporaryDirectory
        # cleanup, including when a notebook cell raises. Windows locks open files.
        def close_server_log():
            stream = ns.get('server_log')
            if stream is not None:
                stream.close()
        self.addCleanup(close_server_log)
        first=cells[0].replace("Path('/kaggle/input')",f'Path({str(self.bundle)!r})')
        first=first.replace("Path('/kaggle/working/soap_prompt_v6_bundle')",f'Path({str(self.root / "nb_bundle")!r})')
        first=first.replace("Path('/kaggle/working/soap_prompt_v6_results')",f'Path({str(self.root / "nb_results")!r})')
        exec(compile(first,'setup','exec'),ns)
        def fake_run(*args,**kwargs):return subprocess.CompletedProcess(args[0],0)
        with patch('subprocess.check_output',return_value='test GPU'),patch('subprocess.run',side_effect=fake_run),patch('shutil.disk_usage',return_value=SimpleNamespace(free=30*2**30)),contextlib.redirect_stdout(io.StringIO()):
            exec(compile(cells[1],'preflight','exec'),ns)
        module=ns['experiment_runner'];server_seen=[False]
        def notebook_api(route,payload=None,timeout=60):
            if route=='/api/version' and not server_seen[0]:
                server_seen[0]=True
                raise OSError('No server before startup')
            return self.fake_api(route,payload,timeout)
        class FakeProcess:
            def poll(self):return None
        with patch.object(module.base,'api',side_effect=notebook_api),patch('subprocess.check_output',return_value='test GPU'),patch('subprocess.run',side_effect=fake_run),patch('subprocess.Popen',return_value=FakeProcess()),patch('shutil.which',return_value='/usr/bin/zstd'),patch('shutil.disk_usage',return_value=SimpleNamespace(free=30*2**30)),patch('urllib.request.urlopen',return_value=io.BytesIO(b'# installer stub')),contextlib.redirect_stdout(io.StringIO()):
            for index,source in enumerate(cells[2:],2):exec(compile(source,f'cell{index}','exec'),ns)
        self.assertTrue(ns['final_archive'].is_file())
        self.assertEqual(len(self.chats),4)
        with ZipFile(ns['final_archive']) as z:self.assertEqual(json.loads(z.read('completion_manifest.json'))['validated_jobs'],4)
        close_server_log()
        self.assertTrue(ns['server_log'].closed)


if __name__=='__main__':unittest.main()
