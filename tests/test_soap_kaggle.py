"""Offline export and mocked-GPU tests; no downloads or GPU required."""
from pathlib import Path
import contextlib
import copy
import importlib.util
import io
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve().parents[1] / 'src/run_soap_kaggle.py'
spec = importlib.util.spec_from_file_location('k', SCRIPT)
k = importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
ITEM = dict(type='object', additionalProperties=False, required=['text','evidence_ids','source_uncertain'],
    properties=dict(text=dict(type='string', minLength=1), evidence_ids=dict(type='array', minItems=1, items=dict(type='string')), source_uncertain=dict(type='boolean')))
SCHEMA = dict(type='object', additionalProperties=False, required=['subjective'], properties=dict(subjective=dict(type='array', items=ITEM)))
OPTIONS = dict(temperature=0, seed=20261013, num_ctx=16384, num_predict=3072, num_thread=4, num_gpu=0)
CANDIDATE = dict(subjective=[dict(text='Reported symptom.', evidence_ids=['turn001'], source_uncertain=False)])
RESPONSE = dict(done=True, done_reason='stop', prompt_eval_count=10, eval_count=10, message=dict(content=json.dumps(CANDIDATE)))


def git_or_gpu(args, **kwargs):
    if args[0] == 'nvidia-smi':return '0, TEST GPU, GPU-test, 16384 MiB, 999.0'
    return '' if 'status' in args else 'testcommit'


def fixture(repo):
    for name in ['configs', 'prompts', 'src']:(repo/name).mkdir(parents=True)
    shutil.copy(SCRIPT, repo/'src/run_soap_kaggle.py')
    k.save(repo/'configs/primock57_split_v1.json',dict(pilot=[x[0] for x in k.PLANS], dataset_commit='dataset',evaluation_reserved=['reserved_case']))
    k.save(repo/'configs/soap_schema_v2.json',SCHEMA)
    (repo/'prompts/soap_system_v3.txt').write_text('Test source-only prompt.\n')
    k.save(repo/'configs/soap_qwen7b_model_v1.json',dict(model_name='qwen2.5:7b',digest='7b-digest',details=dict(quantization_level='Q4_K_M')))
    for case, run_id in k.PLANS:
        for condition in ['reference','asr']:
            inp=repo/f'data/processed/soap_inputs_v1_{run_id}/{case}/{condition}_input.json'
            b=dict(case_id=case,condition=condition,dataset_commit='dataset',source_sha256='source',units=[dict(unit_id='turn001',speaker='patient',text='Exact source wording.')])
            k.save(inp,b)
            req=dict(model='qwen2.5:7b',messages=[dict(role='system',content=(repo/'prompts/soap_system_v3.txt').read_text()+'\n\nOutput JSON schema:\n'+json.dumps(SCHEMA)),dict(role='user',content=k.input_message(b))],format=SCHEMA,options=OPTIONS,stream=False,keep_alive=0)
            base=repo/f'results/soap/qwen7b_v3_{run_id}/{case}/{condition}'
            k.save(base/'request.json',req)
            k.save(base/'run_metadata.json',dict(input_sha256=k.sha(inp),prompt_sha256=k.sha(repo/'prompts/soap_system_v3.txt'),schema_sha256=k.sha(repo/'configs/soap_schema_v2.json'),model=dict(digest='7b-digest'),prompt_version='v3',validation=dict(passed=True)))
    (repo/'.env').write_text('DO_NOT_EXPORT=test')
    (repo/'private_notes.txt').write_text('DO_NOT_EXPORT')


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name);self.repo=self.base/'repo';fixture(self.repo)
    def export(self):
        archive=self.base/'bundle.zip'
        with patch('subprocess.check_output',side_effect=git_or_gpu),contextlib.redirect_stdout(io.StringIO()):k.export_bundle(self.repo,archive)
        root=self.base/'extracted'
        with ZipFile(archive) as z:z.extractall(root)
        return root
    def test_allowlist_roundtrip_and_tamper(self):
        root=self.export();manifest=k.verify_bundle(root)
        self.assertEqual(len(manifest['plans']),4)
        self.assertFalse((root/'.env').exists());self.assertFalse((root/'private_notes.txt').exists())
        (root/'prompts/soap_system_v3.txt').write_text('changed')
        with self.assertRaisesRegex(ValueError,'checksum'):k.verify_bundle(root)
    def test_export_refuses_dirty_repo(self):
        with patch('subprocess.check_output',return_value='?? other.py'):
            with self.assertRaisesRegex(ValueError,'Commit pending'):k.export_bundle(self.repo,self.base/'bundle.zip')
    def test_export_refuses_existing_file(self):
        out=self.base/'existing.zip';out.write_text('preserve')
        with self.assertRaises(FileExistsError):k.export_bundle(self.repo,out)
        self.assertEqual(out.read_text(),'preserve')
    def test_prompt_drift_blocks_export(self):
        (self.repo/'prompts/soap_system_v3.txt').write_text('changed prompt')
        with patch('subprocess.check_output',side_effect=git_or_gpu):
            with self.assertRaisesRegex(ValueError,'differs'):k.export_bundle(self.repo,self.base/'bundle.zip')
    def test_request_control(self):
        cpu=dict(model='qwen2.5:7b',messages=['unchanged'],format=SCHEMA,options=OPTIONS,keep_alive=0,stream=False)
        original=copy.deepcopy(cpu);gpu=k.build_request(cpu,'14b')
        self.assertEqual(cpu,original);self.assertEqual(gpu['messages'],cpu['messages']);self.assertEqual(gpu['format'],cpu['format'])
        self.assertNotIn('num_gpu',gpu['options']);self.assertEqual(gpu['options'],{a:b for a,b in OPTIONS.items() if a!='num_gpu'})
    def test_validation_catches_unknown_id_and_truncation(self):
        candidate,issues=k.validate_response(RESPONSE,SCHEMA,{'turn001'},OPTIONS);self.assertFalse(issues)
        candidate,issues=k.validate_response(RESPONSE,SCHEMA,{'other'},OPTIONS);self.assertTrue(any('citation' in i for i in issues))
        response=dict(RESPONSE,done_reason='length')
        self.assertTrue(k.validate_response(response,SCHEMA,{'turn001'},OPTIONS)[1])
    def test_gpu_run_checkpoint_overwrite_and_no_cpu_fallback(self):
        root=self.export();work=self.base/'results';chats=[];gpu_enabled=[True]
        def fake(route,payload=None,timeout=60):
            if route=='/api/version':return dict(version='test-runtime')
            if route=='/api/tags':return dict(models=[dict(name='qwen2.5:7b',digest='7b-digest',details=dict(quantization_level='Q4_K_M'))])
            if route=='/api/generate':return dict(done=True)
            if route=='/api/ps':return dict(models=[dict(name='qwen2.5:7b',digest='7b-digest',size_vram=123 if gpu_enabled[0] else 0)])
            if route=='/api/chat':chats.append(payload);return RESPONSE
            raise AssertionError(route)
        with patch.object(k,'api',side_effect=fake),patch('subprocess.check_output',side_effect=git_or_gpu),contextlib.redirect_stdout(io.StringIO()):
            out=k.run_case(root,work,'7b','day3_consultation06','asr')
            self.assertTrue(k.read(out/'run_metadata.json')['validation']['passed']);self.assertTrue((self.base/'results.zip').exists())
            with self.assertRaises(FileExistsError):k.run_case(root,work,'7b','day3_consultation06','asr')
            self.assertEqual(len(chats),1)
            gpu_enabled[0]=False
            with self.assertRaisesRegex(ValueError,'GPU residency'):k.run_case(root,work,'7b','day3_consultation06','reference')
            self.assertEqual(len(chats),1)
            failed=work/'qwen7b_v3_gpu_v1/day3_consultation06/reference/run_metadata.json'
            self.assertFalse(k.read(failed)['validation']['passed'])
            self.assertIn('failure',k.read(failed))


if __name__=='__main__':unittest.main()
