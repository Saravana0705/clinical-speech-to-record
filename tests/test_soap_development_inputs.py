import copy
import importlib.util
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('prepare',ROOT/'src/prepare_soap_development_inputs.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)


class PreparationTests(unittest.TestCase):
    def source(self):
        return {'roles':{role:{'audio_duration_seconds':20,'segments':[]} for role in ('doctor','patient')}}

    def segment(self,identifier,words):return dict(segment_id=identifier,text='text',words=[dict(start_seconds=a,end_seconds=b,text=t) for a,b,t in words])

    def test_exact_gap_and_speaker_changes_preserve_all_words(self):
        a=self.source()
        a['roles']['doctor']['segments']=[self.segment('doctor_0001',[(1,2,' A'),(3.5,4,' B'),(6,7,' C')])]
        units,n=p.asr_units('case',a)
        self.assertEqual([u['text'] for u in units],[' A B',' C'])
        self.assertEqual(n,3)
        a['roles']['patient']['segments']=[self.segment('patient_0001',[(2.1,2.2,' X')])]
        units,n=p.asr_units('case',a)
        self.assertEqual([u['text'] for u in units],[' A',' X',' B',' C'])
        self.assertEqual(sum(len(u['source_ids']) for u in units),4)

    def test_reference_tags_and_text_preserved(self):
        ref={'utterances':[dict(utterance_id='u1',speaker='patient',start_seconds=1,end_seconds=2,text='I took <UNSURE>medicine</UNSURE>.')]}
        u=p.reference_units(ref)[0]
        self.assertEqual(u['text'],ref['utterances'][0]['text'])
        self.assertEqual(u['source_ids'],['u1'])

    def test_missing_word_data_rejected(self):
        a=self.source();a['roles']['doctor']['segments']=[dict(segment_id='s1',text='word',words=[])]
        with self.assertRaisesRegex(ValueError,'Missing word'):p.asr_units('case',a)

    def test_duplicate_ids_and_invalid_times_rejected(self):
        a=self.source();s=self.segment('s1',[(1,2,'word')]);a['roles']['doctor']['segments']=[s,copy.deepcopy(s)]
        with self.assertRaisesRegex(ValueError,'Duplicate'):p.asr_units('case',a)
        a['roles']['doctor']['segments']=[self.segment('s1',[(3,2,'word')])]
        with self.assertRaisesRegex(ValueError,'timing'):p.asr_units('case',a)


if __name__=='__main__':unittest.main()
