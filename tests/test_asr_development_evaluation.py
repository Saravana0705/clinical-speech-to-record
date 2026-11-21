"""Offline parser/policy regression tests against the unchanged pilot scripts."""
from pathlib import Path
from unittest.mock import patch
import contextlib
import importlib.util
import io
import json
import platform
import shutil
import tempfile
import unittest
import wave

import jiwer
from praatio import textgrid

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'src/evaluate_asr_development.py'
spec=importlib.util.spec_from_file_location('development_eval_test',SCRIPT)
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        for name in x.LEGACY_HASHES:
            dest=self.root/'src'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy(ROOT/'src'/name,dest)
        self.write('configs/primock57_split_v1.json',dict(dataset_commit=x.DATASET_COMMIT,
            development=list(x.DEVELOPMENT),pilot=list(x.PILOT),evaluation_reserved=[f'held_{i}' for i in range(45)]))
        for i,case in enumerate(x.DEVELOPMENT):
            roles={};all_segments=[]
            for role in ('doctor','patient'):
                audio=self.root/f'data/raw/primock57/audio/{case}_{role}.wav'
                audio.parent.mkdir(parents=True,exist_ok=True)
                with wave.open(str(audio),'wb') as w:
                    w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(b'\x00\x00'*64000)
                tg=textgrid.Textgrid()
                entries=[(0,1,'OK alright no allergy aspirin 50 mg'),(1,2,'<UNSURE>unclear</UNSURE>'),(2,3,'Fine'),(3,4,'')]
                tg.addTier(textgrid.IntervalTier('Speaker',entries,0,4))
                transcript=self.root/f'data/raw/primock57/transcripts/{case}_{role}.TextGrid'
                transcript.parent.mkdir(parents=True,exist_ok=True);tg.save(str(transcript),format='long_textgrid',includeBlankSpaces=True)
                # One same-speaker excluded word and one exactly at the end
                # boundary, which must remain in the hypothesis.
                texts=['okay','all','right','no','allergy','aspirin','50','mg']
                if i % 2: texts[-1]='wrong'
                words=[dict(start_seconds=j/10,end_seconds=j/10+0.05,text=' '+t,probability=0.9) for j,t in enumerate(texts)]
                words += [dict(start_seconds=1.4,end_seconds=1.6,text=' excluded',probability=0.9),
                          dict(start_seconds=2.0,end_seconds=2.0,text=' fine',probability=0.9)]
                segment=dict(segment_id=f'{case}_{role}_0001',speaker=role,start_seconds=0,end_seconds=3,
                    text=' '.join(w['text'] for w in words),words=words)
                roles[role]=dict(audio_duration_seconds=4,runtime_seconds=2,segments=[segment]);all_segments.append(segment)
            self.write(f'results/asr/{x.ASR_EXPERIMENT}/{case}/asr_transcript.json',dict(
                case_id=case,dataset_commit=x.DATASET_COMMIT,experiment_id=x.ASR_EXPERIMENT,
                model=dict(repo_id='fixture',revision='fixed'),device='cpu',compute_type='int8',cpu_threads=4,
                packages={'fixture':'1'},python=platform.python_version(),transcription_settings={'word_timestamps':True},
                roles=roles,segments=all_segments,project_commit='fixture',model_load_seconds=1))
            if case in x.PILOT:self.legacy_parse(case)
        # Generate the legacy V1 and spelling-V2 reports by executing the actual
        # original sources in this temporary fixture. No scorer outputs mocked.
        self.legacy_execute('score_asr_pilot.py')
        self.legacy_execute('rescore_pilot_spelling.py')
        self.subprocess_patch=patch('subprocess.check_output',side_effect=lambda args,**kw:'' if 'status' in args else 'fixture-commit')
        self.subprocess_patch.start();self.addCleanup(self.subprocess_patch.stop)

    def write(self,rel,data):
        p=self.root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data))

    def legacy_execute(self,name):
        source=(self.root/'src'/name).read_text().replace('ROOT = Path(__file__).resolve().parents[1]',f'ROOT = Path({str(self.root)!r})')
        ns={'__file__':str(self.root/'src'/name),'__name__':'fixture_legacy'}
        with patch('subprocess.check_output',side_effect=lambda args,**kw:'' if 'status' in args else 'fixture-commit'),contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source,name,'exec'),ns)

    def legacy_parse(self,case):
        import sys
        with patch.object(sys,'argv',['parse_pilot_transcript.py','--case-id',case]):self.legacy_execute('parse_pilot_transcript.py')

    def prepare(self):
        with contextlib.redirect_stdout(io.StringIO()):x.prepare_references(self.root)

    def test_parser_matches_original_semantics(self):
        case=next(c for c in x.DEVELOPMENT if c not in x.PILOT)
        actual=x.parse_reference(self.root,case)
        source=(self.root/'src/parse_pilot_transcript.py').read_text().replace('ROOT = Path(__file__).resolve().parents[1]',f'ROOT = Path({str(self.root)!r})')
        source=source.replace('if CASE_ID not in split["pilot"]:','if CASE_ID not in split["development"]:')
        import sys
        with patch.object(sys,'argv',['parser','--case-id',case]),contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source,'legacy_parser','exec'),{'__file__':str(self.root/'src/parse_pilot_transcript.py')})
        expected=x.read(self.root/f'data/processed/primock57/pilot/{case}_reference_transcript.json')
        actual.pop('development_parser_sha256');self.assertEqual(actual,expected)

    def test_boundary_same_speaker_exclusion_and_spelling_rules(self):
        self.prepare();case=x.DEVELOPMENT[0]
        row=x.score_speaker(case,'doctor',x.read(x.reference_path(self.root,case)),x.read(x.asr_path(self.root,case)))
        self.assertEqual(row['hypothesis_word_entries_excluded'],1)
        self.assertEqual(row['zero_duration_word_entries'],1)
        self.assertEqual(row['wer'],0)
        self.assertEqual(row['normalized_reference'],'okay all right no allergy aspirin 50 mg fine')
        self.assertEqual(x.canonicalize('no allergy to aspirin 50 mg'),'no allergy to aspirin 50 mg')
        self.assertEqual(row['excluded_annotated_fraction'],1/3)
        # A doctor's exclusion must not remove a patient's clear word at the
        # same time. Also exercise the start-inclusive exclusion boundary.
        ref=x.read(x.reference_path(self.root,case));asr=x.read(x.asr_path(self.root,case))
        for u in ref['utterances']:
            if u['speaker']=='patient' and '<UNSURE>' in u['text']:u['text']='excluded'
        patient=x.score_speaker(case,'patient',ref,asr)
        self.assertEqual(patient['hypothesis_word_entries_excluded'],0)
        self.assertEqual(patient['wer'],0)
        asr['roles']['doctor']['segments'][0]['words'].append(dict(start_seconds=1,end_seconds=1,text='boundary'))
        doctor=x.score_speaker(case,'doctor',ref,asr)
        self.assertEqual(doctor['hypothesis_word_entries_excluded'],2)

    def test_all_12_score_and_reproduce_five_pilot_results(self):
        self.prepare()
        with contextlib.redirect_stdout(io.StringIO()):out=x.score_all(self.root)
        report=x.read(out/'development_wer_report.json');cer=x.read(out/'development_cer_report.json')
        self.assertEqual(len(report['per_case']),12);self.assertEqual(len(report['per_speaker']),24)
        self.assertTrue(report['pilot_regression_passed'])
        self.assertEqual(cer['source_report_sha256'],x.sha(out/'development_wer_report.json'))
        self.assertEqual(report['overall']['reference_words'],sum(r['reference_words'] for r in report['per_speaker']))
        self.assertTrue((out/'development_case_summary.csv').exists())
        with self.assertRaises(FileExistsError):x.score_all(self.root)

    def test_reference_resume_is_verified_and_pilot_bytes_unchanged(self):
        before={c:x.sha(x.reference_path(self.root,c)) for c in x.PILOT}
        self.prepare();self.prepare()
        self.assertEqual(before,{c:x.sha(x.reference_path(self.root,c)) for c in x.PILOT})
        case=next(c for c in x.DEVELOPMENT if c not in x.PILOT)
        x.reference_path(self.root,case).with_suffix('.txt').write_text('changed')
        with self.assertRaises(FileExistsError):self.prepare()

    def test_unknown_tags_and_missing_word_data_fail(self):
        self.prepare();case=x.DEVELOPMENT[0]
        ref=x.read(x.reference_path(self.root,case));asr=x.read(x.asr_path(self.root,case))
        ref['utterances'][0]['text']='<UNKNOWN/>'
        with self.assertRaisesRegex(ValueError,'Unhandled'):x.score_speaker(case,ref['utterances'][0]['speaker'],ref,asr)
        ref=x.read(x.reference_path(self.root,case));asr['roles']['doctor']['segments'][0]['words']=[]
        with self.assertRaisesRegex(ValueError,'Missing word'):x.score_speaker(case,'doctor',ref,asr)

    def test_regression_input_changes_and_reserved_case_blocked(self):
        self.prepare();case=x.PILOT[0]
        p=x.asr_path(self.root,case);d=x.read(p);d['project_commit']='changed';p.write_text(json.dumps(d))
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError,'input bytes'):x.score_all(self.root)
        with self.assertRaisesRegex(ValueError,'seven'):x.parse_reference(self.root,'held_0')

    def test_overlapping_reference_and_invalid_word_timing_fail(self):
        self.prepare();case=x.DEVELOPMENT[0]
        ref=x.read(x.reference_path(self.root,case));asr=x.read(x.asr_path(self.root,case))
        doctor=[u for u in ref['utterances'] if u['speaker']=='doctor'];doctor[1]['start_seconds']=0.5
        with self.assertRaisesRegex(ValueError,'overlap'):x.score_speaker(case,'doctor',ref,asr)
        ref=x.read(x.reference_path(self.root,case));asr['roles']['doctor']['segments'][0]['words'][0]['end_seconds']=99
        with self.assertRaisesRegex(ValueError,'Invalid timing'):x.score_speaker(case,'doctor',ref,asr)


if __name__=='__main__':unittest.main()
