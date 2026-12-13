import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from qwenbench.common import read_jsonl
from qwenbench.experiment import run_suite


class RecoveryTests(unittest.TestCase):
    def test_resume_preserves_completed_work_archives_partial_and_rejects_changed_inputs(self):
        fake_torch=types.SimpleNamespace(OutOfMemoryError=MemoryError,cuda=types.SimpleNamespace(empty_cache=lambda:None))
        runtime=MagicMock(); runtime.return_value.load_s=0; runtime.return_value.metadata.return_value={}
        config={'seed':1,'repeats':2,'quality_seeds':[1],'telemetry_interval_s':1}
        specs=[{'name':'resume-case','batch_size':1}]
        calls=[]
        def measured(rt,cfg,rows,spec,mode,repeat,dest):
            calls.append(repeat)
            (dest/'requests.jsonl').write_text('{}\n')
            return {'status':'ok','tokens_per_s':1}
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict('sys.modules',{'torch':fake_torch}), \
             patch('qwenbench.experiment.Runtime',runtime), \
             patch('qwenbench.experiment.environment',return_value={}), \
             patch('qwenbench.experiment.checked_data',return_value=[{'id':'fixture'}]), \
             patch('qwenbench.experiment.model_manifest',return_value={'revision':'fixture'}), \
             patch('qwenbench.experiment.sha256',return_value='fixture'), \
             patch('qwenbench.experiment.warmup'), \
             patch('qwenbench.experiment.Telemetry',MagicMock()), \
             patch('qwenbench.experiment.run_once',side_effect=measured):
            out=Path(directory)/'suite'
            run_suite(config,specs,'formal','performance',out)
            manifest=(out/'manifest.json').read_bytes()
            first=(out/'summary.jsonl').read_text().splitlines()[0]+'\n'
            (out/'summary.jsonl').write_text(first)
            original=(out/'resume-case-r00/requests.jsonl').read_bytes()
            run_suite(config,specs,'formal','performance',out,resume=True)
            self.assertEqual(calls,[0,1,1])
            self.assertEqual((out/'manifest.json').read_bytes(),manifest)
            self.assertEqual((out/'resume-case-r00/requests.jsonl').read_bytes(),original)
            self.assertEqual(len(list((out/'interrupted').iterdir())),1)
            self.assertEqual(len(read_jsonl(out/'summary.jsonl')),2)
            before=runtime.call_count
            run_suite(config,specs,'formal','performance',out,resume=True)
            self.assertEqual(runtime.call_count,before)
            with self.assertRaises(ValueError):
                run_suite({**config,'seed':2},specs,'formal','performance',out,resume=True)

    def test_injected_oom_is_recorded_and_next_configuration_runs(self):
        class InjectedOOM(RuntimeError):
            pass
        fake_torch=types.SimpleNamespace(OutOfMemoryError=InjectedOOM,
                                          cuda=types.SimpleNamespace(empty_cache=lambda:None))
        class Runtime:
            load_s=0
            def __init__(self,config,spec):
                if spec['name']=='oom-case':
                    raise InjectedOOM('injected, not a hardware capacity measurement')
            def close(self):
                pass
            def metadata(self):
                return {'test_fixture':True}
        config={'seed':1,'repeats':2,'quality_seeds':[1],'telemetry_interval_s':1}
        specs=[{'name':'oom-case','batch_size':1},{'name':'next-case','batch_size':2}]
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict('sys.modules',{'torch':fake_torch}), \
             patch('qwenbench.experiment.Runtime',Runtime), \
             patch('qwenbench.experiment.environment',return_value={}), \
             patch('qwenbench.experiment.checked_data',return_value=[{'id':'fixture'}]), \
             patch('qwenbench.experiment.model_manifest',return_value={'revision':'fixture'}), \
             patch('qwenbench.experiment.sha256',return_value='fixture'), \
             patch('qwenbench.experiment.warmup'), \
             patch('qwenbench.experiment.Telemetry',MagicMock()), \
             patch('qwenbench.experiment.random.Random.shuffle',lambda self,values:None), \
             patch('qwenbench.experiment.run_once',return_value={'status':'ok','tokens_per_s':1}):
            out=Path(directory)/'suite'
            run_suite(config,specs,'calibration','performance',out)
            rows=read_jsonl(out/'summary.jsonl')
            self.assertEqual([r['status'] for r in rows],['oom','ok','ok'])
            self.assertEqual(sum(r['name']=='oom-case' for r in rows),1)
            self.assertTrue((out/'oom-case-r00/failure.json').exists())
