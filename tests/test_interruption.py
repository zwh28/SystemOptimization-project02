import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


class InterruptedBlockTests(unittest.TestCase):
    def test_external_interruption_keeps_original_and_explicit_pair_mapping(self):
        script=Path(__file__).resolve().parents[1]/'scripts/replace_interrupted_round.py'
        names=['cross-base','cross-app','cross-kernel','V3']
        with tempfile.TemporaryDirectory() as folder:
            study=Path(folder)
            original=study/'cross-performance/summary.jsonl'
            replacement=study/'cross-performance-replacement/summary.jsonl'
            original.parent.mkdir(); replacement.parent.mkdir()
            rows=[{'name':name,'repeat':repeat,'status':'ok','artifact':f'original-{name}-{repeat}'}
                  for repeat in range(5) for name in names]
            incoming=[{'name':name,'repeat':0,'status':'ok','artifact':f'replacement-{name}'} for name in names]
            original.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
            replacement.write_text(''.join(json.dumps(r)+'\n' for r in incoming),encoding='utf-8')
            before=original.read_bytes(); incoming_bytes=replacement.read_bytes()
            with patch.object(sys,'argv',[str(script),str(study),'2']):
                runpy.run_path(str(script),run_name='__main__')
            self.assertEqual(original.with_name('summary.before-sleep-replacement.jsonl').read_bytes(),before)
            self.assertEqual(replacement.read_bytes(),incoming_bytes)
            composite=[json.loads(s) for s in original.read_text().splitlines()]
            self.assertEqual(len(composite),20)
            for name in names:
                self.assertEqual({r['repeat'] for r in composite if r['name']==name},set(range(5)))
            for row in composite:
                if row['repeat']==2:
                    self.assertEqual(row['replacement_provenance']['raw_repeat'],0)
                    self.assertTrue(row['artifact'].startswith('replacement-'))
            with patch.object(sys,'argv',[str(script),str(study),'2']):
                with self.assertRaises(FileExistsError):
                    runpy.run_path(str(script),run_name='__main__')
