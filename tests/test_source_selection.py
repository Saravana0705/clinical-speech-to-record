"""Offline tests: synthetic transcripts and mocked Ollama only."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from jsonschema import ValidationError

MODULE_PATH = Path(__file__).resolve().parents[1] / 'src/run_soap_source_selection.py'
spec = importlib.util.spec_from_file_location('source_selection', MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def blank_selection():
    return {section: [] for section in m.LIMITS}


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.units = [dict(unit_id='turn_a', speaker='PATIENT', text='I feel pressure.\nIt has not gone away.'),
                      dict(unit_id='turn_b', speaker='DOCTOR', text='A possible cause; not confirmed.'),
                      dict(unit_id='turn_c', speaker='DOCTOR', text='An assessment is planned, not completed.')]
        self.catalog = m.catalog_for(self.units)

    def test_verbatim_reconstruction_and_source_order(self):
        choice = blank_selection()
        choice['plan'] = [dict(span_ids=['S003', 'S002'], source_uncertain=False)]
        draft, _ = m.reconstruct(choice, self.catalog)
        item = draft['sections']['plan'][0]
        self.assertEqual(item['evidence_ids'], ['turn_b', 'turn_c'])
        for excerpt in item['source_excerpts']:
            original = next(u for u in self.units if u['unit_id'] == excerpt['unit_id'])
            self.assertEqual(excerpt['text'], original['text'])

    def test_unknown_id_rejected(self):
        choice = blank_selection();choice['subjective'] = [dict(span_ids=['S999'], source_uncertain=False)]
        with self.assertRaises(ValidationError):m.reconstruct(choice, self.catalog)

    def test_repeated_id_rejected(self):
        choice = blank_selection();choice['subjective'] = [dict(span_ids=['S001', 'S001'], source_uncertain=False)]
        with self.assertRaises(ValidationError):m.reconstruct(choice, self.catalog)

    def test_free_text_and_cap_violation_rejected(self):
        choice = blank_selection();choice['subjective'] = [dict(span_ids=['S001'], source_uncertain=False, text='Invented statement')]
        with self.assertRaises(ValidationError):m.reconstruct(choice, self.catalog)
        choice['subjective'] = [dict(span_ids=['S001'], source_uncertain=False)] * 11
        with self.assertRaises(ValidationError):m.reconstruct(choice, self.catalog)

    def test_placement_and_repetition_warn_without_silent_edit(self):
        choice = blank_selection();choice['subjective'] = [dict(span_ids=['S001'], source_uncertain=False)]
        choice['objective'] = [dict(span_ids=['S001'], source_uncertain=False)]
        draft, warnings = m.reconstruct(choice, self.catalog)
        self.assertEqual(len(warnings), 2)
        self.assertEqual(len(draft['sections']['objective']), 1)

    def test_duplicate_units_rejected(self):
        with self.assertRaises(ValueError):m.catalog_for(self.units + [self.units[0]])

    def test_full_138_turn_run_and_safeguards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'configs').mkdir()
            (root / 'configs/primock57_split_v1.json').write_text(json.dumps(dict(pilot=['case1'], dataset_commit='dataset')))
            identity = dict(model_name='qwen2.5:7b', digest='digest', details={})
            lock = root / 'configs/soap_qwen7b_model_v1.json'
            lock.write_text(json.dumps(identity))
            units = [dict(unit_id=f'turn_{i}', speaker='PATIENT', text=f'Reported statement {i}.') for i in range(138)]
            units[14]['text'] = 'Pressure remains present. No vomiting.\nExact wording: "unchanged".'
            source = root / 'data/processed/soap_inputs_v1_test/case1'
            source.mkdir(parents=True)
            (source / 'asr_input.json').write_text(json.dumps(dict(case_id='case1', condition='asr', dataset_commit='dataset', source_sha256='source', units=units)))
            calls = []
            selection = blank_selection();selection['subjective'] = [dict(span_ids=['S015'], source_uncertain=False)]
            class Response:
                def __init__(self, obj):self.obj = obj
                def __enter__(self):return io.StringIO(json.dumps(self.obj))
                def __exit__(self, *args):pass
            class Opener:
                def open(self, request, timeout):
                    if request.full_url.endswith('/api/tags'):
                        return Response(dict(models=[dict(name='qwen2.5:7b', digest='digest', details={})]))
                    if request.full_url.endswith('/api/version'):return Response(dict(version='mock'))
                    self_outer.assertTrue(request.full_url.endswith('/api/chat'))
                    payload = json.loads(request.data);calls.append(payload)
                    return Response(dict(done=True, done_reason='stop', prompt_eval_count=100, eval_count=100,
                        message=dict(content=json.dumps(selection))))
            self_outer = self
            def git(args, **kwargs):return '' if 'status' in args else 'commit'
            arguments = ['runner', '--case-id', 'case1', '--condition', 'asr', '--run-id', 'test']
            with patch.object(m, 'ROOT', root), patch.object(sys, 'argv', arguments), \
                 patch('subprocess.check_output', side_effect=git), patch('urllib.request.build_opener', return_value=Opener()), \
                 contextlib.redirect_stdout(io.StringIO()):
                m.main()
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]['options'], m.OPTIONS)
                content = calls[0]['messages'][1]['content'].splitlines()[1:]
                self.assertEqual(len(content), 138)
                for original, line in zip(units, content):
                    self.assertEqual(json.loads(line)['text'], original['text'])
                output = root / 'results/soap/qwen7b_source_select_v1_test/case1/asr'
                draft = json.loads((output / 'soap_evidence_draft.json').read_text())
                self.assertEqual(draft['sections']['subjective'][0]['source_excerpts'][0]['text'], units[14]['text'])
                self.assertEqual(len(json.loads((output / 'unselected_sources.json').read_text())), 137)
                self.assertFalse((output / 'soap_candidate.json').exists())
                with self.assertRaisesRegex(SystemExit, 'Preserve existing run'):m.main()
                self.assertEqual(len(calls), 1)
                arguments[-1] = 'new'
                new_source = root / 'data/processed/soap_inputs_v1_new/case1'
                new_source.mkdir(parents=True)
                (new_source / 'asr_input.json').write_bytes((source / 'asr_input.json').read_bytes())
                lock.write_text(json.dumps(dict(identity, digest='wrong')))
                with self.assertRaisesRegex(ValueError, 'identity lock'):m.main()
                self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
