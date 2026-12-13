import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from qwenbench.runtime import download_model


class DownloadManifestTests(unittest.TestCase):
    def test_repeated_cached_download_keeps_stable_nonrecursive_manifest(self):
        hub=types.ModuleType('huggingface_hub')
        hub.snapshot_download=lambda *args,**kwargs:None
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules',{'huggingface_hub':hub}):
            root=Path(directory)/'.cache/model'
            root.mkdir(parents=True)
            (root/'config.json').write_text('{}')
            (root/'model.safetensors').write_bytes(b'fixture bytes for integrity testing')
            cache=root/'.cache/huggingface'
            cache.mkdir(parents=True)
            (cache/'volatile.json').write_text('{"not_a_model_file":1}')
            config={'model_id':'fixture/model','revision':'fixed','model_dir':str(root)}
            first=download_model(config)
            second=download_model(config)
            self.assertEqual(first,second)
            self.assertEqual(set(second['sha256']),{'config.json','model.safetensors'})
