import copy
from importlib.metadata import version
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from summarize_asr_error_patterns import analyse


class PatternTests(unittest.TestCase):
    def setUp(self):
        # One deletion, one insertion and one substitution across three independent speakers/cases.
        samples=[('a','uh no allergy','no allergy',0,1,0),
                 ('b','take tablet','take a tablet',0,0,1),
                 ('c','five days','nine days',1,0,0)]
        rows=[]
        for case,ref,hyp,s,d,i in samples:
            rows.append(dict(case_id=case,speaker='doctor',normalized_reference=ref,normalized_hypothesis=hyp,
                reference_words=len(ref.split()),substitutions=s,deletions=d,insertions=i,wer=(s+d+i)/len(ref.split())))
        self.report=dict(policy={'policy_id':'clear_intervals_spelling_v2'},jiwer_version=version('jiwer'),
            per_speaker=rows,overall=dict(reference_words=7,substitutions=1,deletions=1,insertions=1,wer=3/7))

    def test_hand_calculated_patterns_and_pooled_wer(self):
        summary,blocks,patterns=analyse(self.report)
        self.assertEqual(summary['errors'],3)
        self.assertAlmostEqual(summary['wer'],3/7)
        self.assertEqual(summary['deleted_filler_tokens'],1)
        self.assertEqual({b['kind'] for b in blocks},{'delete','insert','substitute'})
        self.assertIn({'kind':'substitute','reference':'five','hypothesis':'nine','occurrences':1},patterns)

    def test_changed_saved_score_rejected(self):
        broken=copy.deepcopy(self.report)
        broken['per_speaker'][0]['deletions']=0
        with self.assertRaises(ValueError):analyse(broken)

    def test_duplicate_rows_rejected(self):
        self.report['per_speaker'].append(copy.deepcopy(self.report['per_speaker'][0]))
        with self.assertRaises(ValueError):analyse(self.report)


if __name__=='__main__':unittest.main()
