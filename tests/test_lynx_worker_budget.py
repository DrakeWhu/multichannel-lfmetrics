import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / "examples/lynx/choose_replot_workers.py"
SPEC = importlib.util.spec_from_file_location("worker_budget", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class WorkerBudgetTests(unittest.TestCase):
    def test_missing_or_partial_cache_uses_two_and_complete_cache_uses_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "resolved_parameters.json").write_text(json.dumps({"expected_snapshot_steps": [0, 600]}))
            cache = root / "cache"
            self.assertEqual(MODULE.choose_workers(root, cache), 2)
            cache.mkdir()
            (cache / "step_000000.npz").write_bytes(b"cached")
            self.assertEqual(MODULE.choose_workers(root, cache), 2)
            (cache / "step_000600.npz").touch()
            self.assertEqual(MODULE.choose_workers(root, cache), 2)
            (cache / "step_000600.npz").write_bytes(b"cached")
            self.assertEqual(MODULE.choose_workers(root, cache), 4)

    def test_empty_schedule_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "resolved_parameters.json").write_text('{"expected_snapshot_steps": []}')
            with self.assertRaises(ValueError):
                MODULE.choose_workers(root, root / "cache")
