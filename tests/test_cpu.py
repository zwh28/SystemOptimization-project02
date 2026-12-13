import json
import tempfile
import unittest
from pathlib import Path

from qwenbench.common import percentile, read_jsonl, select_batch
from qwenbench.data import batches, make_data, score
from qwenbench.experiment import effective_tokens


class DataTests(unittest.TestCase):
    def test_reproducible_disjoint_balanced_data(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            make_data(a, 71)
            make_data(b, 71)
            calibration = read_jsonl(Path(a) / "calibration.jsonl")
            formal = read_jsonl(Path(a) / "formal.jsonl")
            self.assertEqual(len(calibration), 24)
            self.assertEqual(len(formal), 120)
            self.assertFalse({r["id"] for r in calibration} & {r["id"] for r in formal})
            for target in [128, 512, 1024]:
                subset = [r for r in formal if r["target_tokens"] == target]
                self.assertEqual(len(subset), 40)
                self.assertEqual({r["answer"]["紧急程度"] for r in subset}, {"高", "普通"})
            self.assertEqual((Path(a) / "formal.jsonl").read_bytes(), (Path(b) / "formal.jsonl").read_bytes())
            self.assertTrue(all(not r["human_reviewed"] for r in formal))

    def test_bucketing_preserves_identity_and_reduces_padding(self):
        rows = [{"id": str(i), "controlled_ids": list(range(n))} for i, n in enumerate([2, 20, 3, 19, 5])]
        original = batches(rows, 2, False, "performance")
        bucketed = batches(rows, 2, True, "performance")
        cost = lambda bs: sum(max(len(r["controlled_ids"]) for r in b) * len(b) for b in bs)
        self.assertLess(cost(bucketed), cost(original))
        self.assertEqual(sorted(r["id"] for b in bucketed for r in b), sorted(r["id"] for r in rows))

    def test_strict_json_and_null_not_confused_with_missing(self):
        expected = {"类别": "故障", "产品": None, "问题现象": "无法启动", "紧急程度": "普通"}
        self.assertTrue(score(json.dumps(expected), expected)["exact"])
        del expected["类别"]
        self.assertFalse(score("```json\n[]\n```", expected)["parse_ok"])
        self.assertEqual(score("{}", {"产品": None})["correct_fields"], 0)
        self.assertFalse(score("前言{}", expected)["parse_ok"])


class MeasurementTests(unittest.TestCase):
    def test_eos_and_padding_not_overcounted(self):
        self.assertEqual(effective_tokens([4, 7, 9, 9], {7}, 9, False), 2)
        self.assertEqual(effective_tokens([4, 5, 9, 9], {7}, 9, False), 2)
        self.assertEqual(effective_tokens([4, 7, 9, 9], {7}, 9, True), 4)

    def test_percentile_interpolates(self):
        self.assertEqual(percentile([1, 3], .5), 2)
        self.assertEqual(percentile([5], .95), 5)
        self.assertIsNone(percentile([], .5))

    def test_selection_uses_calibration_only_and_excludes_oom(self):
        rows = []
        for batch, values in [(1, [10, 11, 9]), (2, [11, 10, 12]), (4, [80])]:
            rows.extend({"split": "calibration", "batch_size": batch, "status": "ok", "tokens_per_s": v} for v in values)
        rows.append({"split": "calibration", "batch_size": 4, "status": "oom"})
        self.assertEqual(select_batch(rows, 3), 1)  # Overlapping SD interval: choose smaller batch.
        rows[0]["split"] = "formal"
        with self.assertRaises(ValueError):
            select_batch(rows, 3)

    def test_cpu_environment_cannot_silently_run_gpu_benchmark(self):
        import types
        from unittest.mock import patch
        from qwenbench.runtime import Runtime
        fake_torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:False))
        fake_transformers=types.ModuleType('transformers')
        fake_models=types.ModuleType('transformers.models')
        fake_qwen=types.ModuleType('transformers.models.qwen3_5')
        fake_qwen.modeling_qwen3_5=object()
        with patch.dict('sys.modules',{'torch':fake_torch,'transformers':fake_transformers,
                        'transformers.models':fake_models,'transformers.models.qwen3_5':fake_qwen}):
            with self.assertRaisesRegex(RuntimeError,'CUDA.*required'):
                Runtime({}, {})


if __name__ == "__main__":
    unittest.main()
