"""Offline integration tests. No model download, CUDA, or real clinical audio."""
import ast
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('comparison',ROOT/'src/run_asr_gpu_comparison.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


class FakeModel:
    def __init__(self,*args,**kwargs):
        self.model=SimpleNamespace(device=kwargs['device'],compute_type=kwargs['compute_type'])
    def transcribe(self,path,**settings):
        words=[SimpleNamespace(start=1.,end=1.4,word=' no',probability=.9),
               SimpleNamespace(start=1.4,end=2.,word=' sputum',probability=.9)]
        segment=SimpleNamespace(start=1.,end=2.,text=' no sputum',words=words,avg_logprob=-.1,no_speech_prob=.01)
        return iter([segment]),SimpleNamespace(duration_after_vad=2.)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'repo';self.root.mkdir()
        for d in ['src','configs','data/raw/primock57/audio','results/evaluation/asr_development_clear_intervals_spelling_v2']:
            (self.root/d).mkdir(parents=True)
        scoring=ROOT/'src/evaluate_asr_development.py'
        # The existing project scorer is an explicit dependency, not replaced by a stub.
        if not scoring.exists():self.fail('Run tests from the project containing src/evaluate_asr_development.py')
        shutil.copyfile(scoring,self.root/'src/evaluate_asr_development.py')
        spec=importlib.util.spec_from_file_location('test_fixed_scoring',scoring)
        self.scoring=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.scoring)
        c.save(self.root/'configs/primock57_split_v1.json',dict(dataset_commit=c.DATASET_COMMIT,development=c.CASES,evaluation_reserved=['reserved']))
        c.save(self.root/'configs/asr_critical_span_regression_v2.json',dict(scope='synthetic test'))
        self.pins={};scores=[]
        for case in c.CASES:
            folder=self.root/f'data/processed/primock57/{"pilot" if case=="day5_consultation08" else "development"}'
            folder.mkdir(parents=True,exist_ok=True)
            ref=dict(case_id=case,utterances=[dict(speaker=r,start_seconds=1.,end_seconds=2.,text='no sputum') for r in c.ROLES])
            refpath=folder/(case+'_reference_transcript.json');c.save(refpath,ref)
            meta=dict(case_id=case,dataset_commit=c.DATASET_COMMIT,transcription_settings=c.SETTINGS,
                model=dict(repo_id='Systran/faster-whisper-small.en',revision=c.SMALL_REVISION),roles={})
            for role in c.ROLES:
                wav=self.root/f'data/raw/primock57/audio/{case}_{role}.wav'
                with wave.open(str(wav),'wb') as w:
                    w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b'\0\0'*160000)
                meta['roles'][role]=dict(audio_sha256=c.sha(wav),audio_duration_seconds=10.,segments=[dict(text='no sputum',words=[dict(start_seconds=1.,end_seconds=1.4,text='no'),dict(start_seconds=1.4,end_seconds=2.,text='sputum')])])
                scores.append(self.scoring.score_speaker(case,role,ref,meta))
            baseline=self.root/f'results/asr/small_en_cpu_int8_words_v2/{case}/asr_transcript.json'
            baseline.parent.mkdir(parents=True);c.save(baseline,meta)
            self.pins[case]=(c.sha(refpath),c.sha(baseline))
        c.save(self.root/'results/evaluation/asr_development_clear_intervals_spelling_v2/development_wer_report.json',
            dict(policy={'policy_id':'clear_intervals_spelling_v2'},jiwer_version='4.0.0',per_speaker=scores))
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(c,'PINS',self.pins))
        self.stack.enter_context(patch.object(c.subprocess,'check_output',side_effect=lambda args,**kw:'' if '--porcelain' in args else 'test-runtime'))

    def export(self):
        archive=self.root.parent/'bundle.zip';c.export_bundle(self.root,archive)
        bundle=self.root.parent/'bundle';bundle.mkdir()
        with ZipFile(archive) as z:z.extractall(bundle)
        return bundle

    def test_full_roundtrip_with_mocked_gpu_and_models(self):
        bundle=self.export();work=self.root.parent/'work'
        modeldir=self.root.parent/'model';modeldir.mkdir();(modeldir/'model.bin').write_bytes(b'fake model')
        fake_ct=SimpleNamespace(get_cuda_device_count=lambda:1,get_supported_compute_types=lambda *a:{'float16'})
        fake_hf=SimpleNamespace(HfApi=lambda:SimpleNamespace(model_info=lambda *a:SimpleNamespace(sha='a'*40)),snapshot_download=lambda **kw:str(modeldir))
        with patch.dict(sys.modules,{'ctranslate2':fake_ct,'faster_whisper':SimpleNamespace(WhisperModel=FakeModel),'huggingface_hub':fake_hf}),patch.object(c,'version',side_effect=lambda n:c.PACKAGES.get(n,'test')):
            c.run_comparison(bundle,work)
            archive=c.finalize(bundle,work)
        self.assertEqual(len(list(work.glob('*/*/asr_transcript.json'))),6)
        self.assertEqual(c.read(work/'final_validation.json')['validated_case_runs'],6)
        self.assertEqual([r['wer'] for r in c.read(work/'comparison_summary.json')['pooled']],[0.,0.,0.])
        with ZipFile(archive) as z:self.assertIsNone(z.testzip())
        meta=next(work.glob('*/*/asr_transcript.json'));bad=c.read(meta);bad['device']='cpu';c.save(meta,bad)
        with self.assertRaisesRegex(ValueError,'settings/device'):c.finalize(bundle,work)

    def test_baseline_mutation_rejected(self):
        path=self.root/f'results/asr/small_en_cpu_int8_words_v2/{c.CASES[0]}/asr_transcript.json'
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'Pinned'):self.export()

    def test_changed_audio_rejected(self):
        path=self.root/f'data/raw/primock57/audio/{c.CASES[0]}_doctor.wav'
        with path.open('ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'Audio differs'):self.export()

    def test_reserved_case_rejected(self):
        path=self.root/'configs/primock57_split_v1.json';d=c.read(path);d['evaluation_reserved']=[c.CASES[0]];c.save(path,d)
        with self.assertRaisesRegex(ValueError,'split mismatch'):self.export()

    def test_manifest_tampering_rejected(self):
        bundle=self.export();(bundle/'baseline_scores.json').write_text('[]')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):c.verify(bundle)

    def test_notebook_cells_compile(self):
        nb=c.read(ROOT/'notebooks/Kaggle_ASR_Small_Medium_V1.ipynb')
        for cell in nb['cells']:
            if cell['cell_type']=='code':ast.parse(''.join(cell['source']))


if __name__=='__main__':unittest.main()
