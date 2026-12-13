import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwenbench.audit import audit_suite, paired_speedup
from qwenbench.common import write_json, write_jsonl


class AuditTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        artifact = root / 'run'
        artifact.mkdir()
        data = root / 'data'
        data.mkdir()
        write_jsonl(data / 'calibration.prepared.jsonl', [{'id':'a', 'answer':{}}])
        write_json(root / 'manifest.json', {'split':'calibration', 'mode':'performance', 'limit':1,
                   'repeats':1, 'specs':[{'name':'s'}], 'config':{'performance_tokens':2}})
        write_jsonl(artifact / 'requests.jsonl', [{'id':'a','output_tokens':2,'output_ids':[8,9],'completion_s':1.5}])
        row={'name':'s','repeat':0,'status':'ok','artifact':str(artifact),'output_tokens':2,
             'elapsed_s':2.0,'tokens_per_s':1.0,'peak_allocated_bytes':10,'peak_reserved_bytes':20,
             'request_p50_s':1.5,'request_p95_s':1.5}
        write_jsonl(root / 'summary.jsonl',[row])
        return root, row

    def test_audit_detects_corrupted_token_accounting(self):
        import os
        with tempfile.TemporaryDirectory() as directory:
            root,row=self.fixture(directory)
            previous=Path.cwd()
            try:
                os.chdir(root)
                self.assertEqual(audit_suite(root)['status'],'ok')
                row['output_tokens']=3
                write_jsonl(root/'summary.jsonl',[row])
                result=audit_suite(root)
                self.assertEqual(result['status'],'failed')
                self.assertTrue(any('token count' in issue for issue in result['issues']))
            finally:
                os.chdir(previous)

    def test_audit_rejects_duplicate_repeat_even_with_expected_total(self):
        import os
        with tempfile.TemporaryDirectory() as directory:
            root,row=self.fixture(directory)
            manifest=json.loads((root/'manifest.json').read_text())
            manifest['repeats']=2
            write_json(root/'manifest.json',manifest)
            write_jsonl(root/'summary.jsonl',[row,row])
            previous=Path.cwd()
            try:
                os.chdir(root)
                self.assertTrue(any('duplicate repeats' in i for i in audit_suite(root)['issues']))
            finally:
                os.chdir(previous)

    def test_paired_speedup_preserves_repeat_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'summary.jsonl'
            rows=[]
            for repeat,rate in enumerate([10,20,40]):
                rows.extend([{'name':'a','repeat':repeat,'status':'ok','tokens_per_s':rate},
                             {'name':'b','repeat':repeat,'status':'ok','tokens_per_s':2*rate}])
            write_jsonl(path,list(reversed(rows)))
            result=paired_speedup(path,'a','b')
            self.assertEqual(result['paired_repeats'],3)
            self.assertAlmostEqual(result['geometric_mean'],2)
            self.assertAlmostEqual(result['bootstrap95'][0],2)
            self.assertAlmostEqual(result['bootstrap95'][1],2)
