"""Offline regression checks for the deliberately limited research skeleton."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from check_fhir_research_example import check


class ExampleTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads((ROOT / 'examples/fhir_r4/soap_document_synthetic_v1.json').read_text(encoding='utf-8'))

    def rejects(self, mutate):
        document = copy.deepcopy(self.document)
        mutate(document)
        with self.assertRaises(ValueError):
            check(document)

    def test_example_passes_without_claiming_conformance(self):
        result = check(self.document)
        self.assertEqual(result['project_skeleton_checks'], 'PASS')
        self.assertEqual(result['official_fhir_validation'], 'NOT RUN')

    def test_identifier_required(self):
        self.rejects(lambda d: d.pop('identifier'))

    def test_timestamp_required(self):
        self.rejects(lambda d: d.pop('timestamp'))

    def test_composition_first(self):
        self.rejects(lambda d: d['entry'].reverse())

    def test_unresolved_subject(self):
        self.rejects(lambda d: d['entry'][0]['resource']['subject'].update(reference='Patient/missing'))

    def test_duplicate_url(self):
        self.rejects(lambda d: d['entry'].__setitem__(2, copy.deepcopy(d['entry'][1])))

    def test_section_missing(self):
        self.rejects(lambda d: d['entry'][0]['resource']['section'].pop())

    def test_script_rejected(self):
        self.rejects(lambda d: d['entry'][0]['resource']['section'][0]['text'].update(div='<div xmlns="http://www.w3.org/1999/xhtml"><script>bad()</script></div>'))

    def test_wrong_namespace(self):
        self.rejects(lambda d: d['entry'][0]['resource']['section'][0]['text'].update(div='<div><p>Text</p></div>'))

    def test_final_status_rejected_by_project_policy(self):
        self.rejects(lambda d: d['entry'][0]['resource'].update(status='final'))


if __name__ == '__main__':
    unittest.main()
