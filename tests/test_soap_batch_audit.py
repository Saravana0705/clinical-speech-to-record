import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
spec=importlib.util.spec_from_file_location('audit',ROOT/'src/audit_soap_development_batch.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


class AuditTests(unittest.TestCase):
    def test_valid_and_invalid_citations_in_same_item_detected(self):
        source={'units':[{'unit_id':'allowed'}]}
        candidate={'subjective':[{'text':'Combined statement','evidence_ids':['allowed','made_up']}]}
        issues=a.citation_issues(candidate,source)
        self.assertEqual(issues[0]['invalid_ids'],['made_up'])
        self.assertEqual(issues[0]['item_number'],1)
        self.assertEqual(candidate['subjective'][0]['evidence_ids'],['allowed','made_up'])

    def test_valid_ids_do_not_establish_semantic_correctness(self):
        self.assertEqual(a.citation_issues({'plan':[{'text':'Unsupported meaning','evidence_ids':['u']}]}, {'units':[{'unit_id':'u'}]}),[])

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/'audit';out.mkdir();marker=out/'keep.txt';marker.write_text('original')
            with self.assertRaises(FileExistsError):a.write_new({},out)
            self.assertEqual(marker.read_text(),'original')

    def test_archive_windows_paths_supported(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'input.zip'
            with ZipFile(path,'w') as z:z.writestr('case\\file.json','{}')
            self.assertEqual(a.archive_files(path),{'case/file.json':b'{}'})


if __name__=='__main__':unittest.main()
