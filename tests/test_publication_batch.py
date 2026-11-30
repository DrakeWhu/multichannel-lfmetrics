import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

from lfmetrics.publication_batch import render_publication_frames
from test_publication_fig9_v3 import write_field_file, write_particle_file


class PublicationBatchTests(unittest.TestCase):
    def test_cli_executes_spawned_workers_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = write_particle_file(root / "3D/openpmd_000700.h5")
            write_field_file(root / "fields3D/openpmd_000700.h5")
            tracked = root / "ids.npy"
            np.save(tracked, ids[::5])
            result = subprocess.run([
                sys.executable, "-B", "-m", "lfmetrics.cli",
                "render-publication-frames", str(root), "--ids", str(tracked),
                "--output-dir", str(root / "rendered"),
                "--case-label", "CLI integration", "--workers", "2",
                "--steps", "700",
            ], capture_output=True, text=True, env=os.environ.copy())
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((root / "rendered/batch_summary.json").read_text())
            self.assertEqual(summary["frames"][0]["status"], "rendered")
            self.assertTrue(Path(summary["frames"][0]["result"]["output_png"]).is_file())

    def test_serial_and_spawned_workers_produce_identical_images_and_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (700, 701):
                ids = write_particle_file(root / "3D" / f"openpmd_{step:06d}.h5",
                                          step=step, time_s=step * 1e-16)
                write_field_file(root / "fields3D" / f"openpmd_{step:06d}.h5",
                                 step=step, time_s=step * 1e-16)
            tracked = root / "ids.npy"
            np.save(tracked, np.append(ids[::5], np.uint64(2**63 + 17)))
            summaries = []
            for workers in (1, 2):
                summaries.append(render_publication_frames(
                    root, tracked, root / str(workers), case_label="same cohort",
                    workers=workers, snapshot_options={"dpi": 60},
                ))
            for first, second in zip(summaries[0]["frames"], summaries[1]["frames"]):
                self.assertEqual(first["step"], second["step"])
                self.assertEqual(first["status"], "rendered")
                self.assertEqual(second["status"], "rendered")
                np.testing.assert_array_equal(
                    mpimg.imread(first["result"]["output_png"]),
                    mpimg.imread(second["result"]["output_png"]),
                )
                a = json.loads(Path(first["result"]["manifest_json"]).read_text())
                b = json.loads(Path(second["result"]["manifest_json"]).read_text())
                for result in (a["result"], b["result"]):
                    result.pop("output_png")
                    result.pop("manifest_json")
                self.assertEqual(a, b)

    def test_absent_cohort_is_recorded_without_reselection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_particle_file(root / "3D/openpmd_000700.h5")
            write_field_file(root / "fields3D/openpmd_000700.h5")
            tracked = root / "ids.npy"
            np.save(tracked, np.array([99999], dtype=np.uint64))
            summary = render_publication_frames(
                root, tracked, root / "result", case_label="absent",
            )
            self.assertEqual(summary["frames"][0]["status"], "absent")
            self.assertEqual(list((root / "result").rglob("*.png")), [])
            self.assertTrue((root / "result/batch_summary.json").exists())

    def test_invalid_inputs_fail_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = write_particle_file(root / "3D/openpmd_000700.h5")
            write_field_file(root / "fields3D/openpmd_000700.h5")
            tracked = root / "ids.npy"
            np.save(tracked, ids[:3])
            output = root / "result"
            for workers in (0, -1, True, 1.5):
                with self.subTest(workers=workers), self.assertRaises(ValueError):
                    render_publication_frames(root, tracked, output,
                                              case_label="invalid", workers=workers)
            with self.assertRaises(ValueError):
                render_publication_frames(root, tracked, output,
                                          case_label="invalid", steps=[700, 700])
            self.assertFalse(output.exists())
            (root / "fields3D/openpmd_000700.h5").unlink()
            write_field_file(root / "fields3D/openpmd_000701.h5", step=701)
            with self.assertRaises(ValueError):
                render_publication_frames(root, tracked, output, case_label="mismatch")
            self.assertFalse(output.exists())

    def test_existing_batch_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                render_publication_frames(root, root / "ids.npy", root, case_label="existing")


if __name__ == "__main__":
    unittest.main()
