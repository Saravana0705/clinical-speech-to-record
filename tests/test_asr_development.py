"""Offline scope, baseline-lock and mocked transcription tests; no model required."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import contextlib
import importlib.util
import io
import json
import platform
import sys
import tempfile
import unittest
import wave

SCRIPT=Path(__file__).resolve().parents[1]/'src/run_asr_development.py'
spec=importlib.util.spec_from_file_location('asr_development_test',SCRIPT)
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.packages={name:'test-version' for name in x.PACKAGE_NAMES}
        self.model=dict(repo_id='Systran/faster-whisper-small.en',revision='fixed-test-revision')
        self.write('configs/asr_small_en_model_v1.json',self.model)
        self.write('configs/primock57_split_v1.json',dict(dataset_commit=x.DATASET_COMMIT,
            development=list(x.PILOT+x.REMAINING),pilot=list(x.PILOT),evaluation_reserved=['reserved_case']))
        for case in x.PILOT:
            self.write(f'results/asr/{x.EXPERIMENT}/{case}/asr_transcript.json',dict(
                case_id=case,dataset_commit=x.DATASET_COMMIT,experiment_id=x.EXPERIMENT,
                model=self.model,device='cpu',compute_type='int8',cpu_threads=4,
                transcription_settings=x.SETTINGS,packages=self.packages,
                python=platform.python_version(),project_commit='pilot-commit'))
        for case in x.REMAINING:
            for role in ['doctor','patient']:
                p=self.root/f'data/raw/primock57/audio/{case}_{role}.wav';p.parent.mkdir(parents=True,exist_ok=True)
                with wave.open(str(p),'wb') as w:
                    w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b'\x00\x00'*1600)
        for attr,value in [('ROOT',self.root),('DATASET',self.root/'data/raw/primock57'),('SPLIT_PATH',self.root/'configs/primock57_split_v1.json'),('MODEL_CONFIG',self.root/'configs/asr_small_en_model_v1.json')]:
            p=patch.object(x,attr,value);p.start();self.addCleanup(p.stop)
        p=patch.object(x,'version',side_effect=self.packages.__getitem__);p.start();self.addCleanup(p.stop)
        p=patch.object(x,'git',side_effect=lambda *args:'' if 'status' in args else 'new-commit');p.start();self.addCleanup(p.stop)
        self.snapshots=[];self.loads=[];self.transcriptions=[];self.fail_patient=False
        fw=ModuleType('faster_whisper');hf=ModuleType('huggingface_hub')
        owner=self
        class FakeModel:
            def __init__(self,path,**kwargs):owner.loads.append((path,kwargs))
            def transcribe(self,path,**settings):
                owner.transcriptions.append((path,settings))
                if owner.fail_patient and path.endswith('_patient.wav'):raise RuntimeError('Mock inference failure')
                word=SimpleNamespace(start=0.01,end=0.05,word=' Hello',probability=0.9)
                segment=SimpleNamespace(start=0,end=0.1,text=' Hello',avg_logprob=-0.1,no_speech_prob=0.01,words=[word])
                return iter([segment]),SimpleNamespace(duration_after_vad=0.1)
        def snapshot(**kwargs):owner.snapshots.append(kwargs);return str(owner.root/'model-cache')
        fw.WhisperModel=FakeModel;hf.snapshot_download=snapshot
        p=patch.dict(sys.modules,{'faster_whisper':fw,'huggingface_hub':hf});p.start();self.addCleanup(p.stop)

    def write(self,rel,value):
        p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value))

    def test_preflight_all_seven_without_model_loading(self):
        with contextlib.redirect_stdout(io.StringIO()):x.preflight()
        self.assertEqual(self.loads,[]);self.assertEqual(self.snapshots,[])
        self.assertEqual(set(x.REMAINING)|set(x.PILOT),set(x.read(x.SPLIT_PATH)['development']))

    def test_reserved_and_pilot_cases_refused(self):
        for case in ['reserved_case',x.PILOT[0]]:
            with self.assertRaisesRegex(ValueError,'seven'):x.check_case(case)
        self.assertEqual(self.loads,[])

    def test_changed_packages_and_settings_blocked(self):
        with patch.object(x,'version',return_value='changed'):
            with self.assertRaisesRegex(ValueError,'package'):x.check_context()
        p=self.root/f'results/asr/{x.EXPERIMENT}/{x.PILOT[0]}/asr_transcript.json'
        d=x.read(p);d['transcription_settings']['beam_size']=1;p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'settings'):x.check_context()

    def test_dirty_tree_and_bad_audio_blocked(self):
        with patch.object(x,'git',return_value='?? pending.py'):
            with self.assertRaisesRegex(ValueError,'Commit pending'):x.check_context()
        p=self.root/f'data/raw/primock57/audio/{x.REMAINING[0]}_doctor.wav'
        with wave.open(str(p),'wb') as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(8000);w.writeframes(b'\x00\x00'*800)
        with self.assertRaisesRegex(ValueError,'16 kHz'):x.check_case(x.REMAINING[0])

    def test_complete_mock_run_matches_locked_settings_and_outputs(self):
        with patch('subprocess.check_output',side_effect=lambda args,**kw:'' if 'status' in args else 'new-commit'),contextlib.redirect_stdout(io.StringIO()):x.run_case(x.REMAINING[0])
        self.assertEqual(len(self.transcriptions),2)
        self.assertTrue(self.snapshots[0]['local_files_only'])
        self.assertEqual(self.snapshots[0]['revision'],self.model['revision'])
        self.assertEqual(self.loads[0][1],dict(device='cpu',compute_type='int8',cpu_threads=4,num_workers=1,local_files_only=True))
        self.assertTrue(all(settings==x.SETTINGS for _,settings in self.transcriptions))
        folder=self.root/f'results/asr/{x.EXPERIMENT}/{x.REMAINING[0]}'
        d=x.read(folder/'asr_transcript.json');words=x.read(folder/'asr_words.json')
        self.assertEqual(d['transcription_settings'],x.SETTINGS)
        self.assertEqual(len(d['baseline_locks']),5)
        self.assertEqual(d['runner_sha256'],x.sha(SCRIPT))
        self.assertEqual({w['speaker'] for w in words},{'doctor','patient'})
        self.assertEqual(len({w['word_id'] for w in words}),2)
        with self.assertRaises(FileExistsError):x.run_case(x.REMAINING[0])

    def test_failure_preserves_completed_speaker_and_blocks_overwrite(self):
        self.fail_patient=True
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError,'Mock inference'):x.run_case(x.REMAINING[0])
        folder=self.root/f'results/asr/{x.EXPERIMENT}/{x.REMAINING[0]}'
        self.assertTrue((folder/'doctor_asr.json').is_file())
        self.assertFalse((folder/'asr_transcript.json').exists())
        with self.assertRaises(FileExistsError):x.run_case(x.REMAINING[0])


if __name__=='__main__':unittest.main()
