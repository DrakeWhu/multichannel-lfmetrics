import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py

from test_publication_fig9_v3 import write_field_file, write_particle_file

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "examples/lynx/run_publication_analysis.py"
spec = importlib.util.spec_from_file_location("lynx_analysis", RUNNER)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class LynxRestartTests(unittest.TestCase):
    def make_case(self, root):
        run = root / "run"
        for step in (700, 701):
            particle = run / "3D" / f"openpmd_{step:06d}.h5"
            write_particle_file(particle, step=step, time_s=step * 1e-16)
            with h5py.File(particle, "r+") as h5:
                dataset = h5[f"data/{step}/particles/electrons/momentum/z"]
                dataset[...] = dataset[...] * 100
            write_field_file(run / "fields3D" / f"openpmd_{step:06d}.h5",
                             step=step, time_s=step * 1e-16)
        (run / "SIM_DONE.json").write_text("{}")
        (run / "resolved_parameters.json").write_text(json.dumps({
            "run_mode": "production", "max_steps": 701,
            "expected_snapshot_steps": [700, 701],
        }))
        (run / "context.txt").write_text("case=soft_i022_c003\n")
        proof = root / "proof.json"
        proof.write_text(json.dumps({"analysis_sha": "a" * 40,
                                    "analysis_repo": str(REPO),
                                    "tracked_files_clean": True}))
        return run, proof

    def invoke(self, run, proof, output, *extra):
        result = subprocess.run([
            sys.executable, "-B", str(RUNNER), str(run), "--output", str(output),
            "--source-validation", str(proof), "--source-sha", "a" * 40,
            "--workers", "2", *extra,
        ], capture_output=True, text=True, env=os.environ.copy())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_full_pipeline_then_partial_restart_keeps_original_products(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, proof = self.make_case(root)
            original = root / "original"
            self.invoke(run, proof, original)
            self.assertEqual(read_json(original / "analysis_provenance.json")["status"], "PASS")
            self.assertTrue((original / "fig9/step_000700/manifest.json").is_file())
            original_ids = (original / "selection/final_bunch_ids.npy").read_bytes()
            # Simulate an interrupted gallery: only step 700 is complete there.
            (original / "fig9/step_000701").unlink()
            plan = runner.make_plan(run, original)
            self.assertEqual(plan["reused_steps"], [700])
            self.assertEqual(plan["pending_steps"], [701])
            resumed = root / "resumed"
            result = self.invoke(run, proof, resumed, "--reuse", str(original))
            self.assertNotIn("stage=analyze-case", result.stdout)
            self.assertNotIn("stage=backtrack-bunch", result.stdout)
            self.assertTrue((resumed / "selection").is_symlink())
            self.assertEqual((resumed / "selection/final_bunch_ids.npy").read_bytes(), original_ids)
            self.assertEqual((resumed / "fig9/step_000700").resolve(),
                             (original / "fig9/step_000700").resolve())
            self.assertTrue((resumed / "fig9/step_000701/manifest.json").is_file())
            self.assertEqual(read_json(resumed / "fig9_new/batch_summary.json")["workers"], 2)
            done = read_json(resumed / "analysis_provenance.json")
            self.assertEqual([item["status"] for item in done["frames"]], ["reused", "rendered"])
            self.assertFalse((original / "fig9/step_000701").exists())
            # Fully completed restarts only link products; no heavy CLI runs.
            linked = root / "linked"
            result = self.invoke(run, proof, linked, "--reuse", str(resumed))
            self.assertNotIn("[LYNX] stage=", result.stdout)
            self.assertEqual(len(read_json(linked / "analysis_provenance.json")["frames"]), 2)
            # The LYNX replot path refreshes all figures while preserving products.
            refreshed = root / "refreshed"
            self.invoke(run, proof, refreshed, "--reuse", str(resumed), "--rerender",
                        "--magnetic-style", "circulation", "--particle-cache-dir", str(root / "cache"),
                        "--workers", "4")
            refreshed_summary = read_json(refreshed / "analysis_provenance.json")
            self.assertEqual(refreshed_summary["workers"], 4)
            self.assertEqual(refreshed_summary["plan"]["reused_steps"], [])
            self.assertEqual([frame["status"] for frame in refreshed_summary["frames"]], ["rendered"] * 2)
            self.assertTrue((root / "cache/step_000700.npz").is_file())
            warmed = root / "warmed"
            self.invoke(run, proof, warmed, "--reuse", str(refreshed), "--rerender",
                        "--magnetic-style", "circulation", "--particle-cache-dir", str(root / "cache"))
            self.assertTrue(all(frame["performance"]["cache_hit"] for frame in
                                read_json(warmed / "fig9_new/batch_summary.json")["frames"]))
            # Source threshold mismatch fails during planning, before output creation.
            summary = original / "selection/selection_summary.json"
            data = read_json(summary)
            data["energy_threshold_MeV"] = 100
            summary.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                runner.make_plan(run, original)

    def test_missing_diagnostic_and_wrong_source_fail_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, proof = self.make_case(root)
            plan = runner.make_plan(run)
            with self.assertRaises(ValueError):
                runner.execute(plan, root / "out", proof, "b" * 40)
            self.assertFalse((root / "out").exists())
            (run / "fields3D/openpmd_000701.h5").unlink()
            with self.assertRaises(ValueError):
                runner.make_plan(run)

    def test_pair_launcher_preflights_both_runs_before_submitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "soft").mkdir()
            (root / "hard").mkdir()
            soft, _ = self.make_case(root / "soft")
            hard, _ = self.make_case(root / "hard")
            (hard / "context.txt").write_text("case=hard_i017_c000\n")
            old = soft / "post/publication_0faa3951_e20"
            for name in ("particle_summary_e5.csv", "selection/final_bunch_ids.npy",
                         "selection/final_bunch_state.npz", "backtracking/bunch_trajectories.npz",
                         "backtracking/particle_origin.csv", "backtracking/frame_summary.csv"):
                target = old / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            (old / "plots_e5/electrons").mkdir(parents=True)
            (old / "selection/selection_summary.json").write_text(json.dumps({
                "energy_threshold_MeV": 20, "forward_only": True, "species": "electrons",
                "source_step": 701, "source_h5": str(soft / "3D/openpmd_000701.h5"),
            }))
            (old / "backtracking/tracking_summary.json").write_text(json.dumps({
                "steps": [700, 701], "all_final_ids_present_at_final_step": True,
            }))
            bundle = root / "bundle"
            bundle.mkdir()
            for kind, run in (("soft_i022_c003", soft), ("hard_i017_c000", hard)):
                (bundle / f"last_production_{kind}.txt").write_text(str(run))
            fakebin = root / "bin"
            fakebin.mkdir()
            mock = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
name = Path(sys.argv[0]).name
root = Path(os.environ['LYNX_MOCK_ROOT'])
if name == 'git':
    if sys.argv[3:] == ['rev-parse', 'HEAD']: print('a' * 40)
    elif sys.argv[3:] != ['status', '--porcelain', '--untracked-files=no']: sys.exit(9)
elif name == 'sbatch':
    log = root / 'submissions.json'
    rows = json.loads(log.read_text()) if log.exists() else []
    rows.append(sys.argv[1:])
    log.write_text(json.dumps(rows))
    print(str(900000 + len(rows)) + ';lynx')
elif name != 'squeue': sys.exit(10)
"""
            for command in ("git", "sbatch", "squeue"):
                path = fakebin / command
                path.write_text(mock)
                path.chmod(0o755)
            env = dict(os.environ, PATH=str(fakebin) + os.pathsep + os.environ["PATH"],
                       LYNX_MOCK_ROOT=str(root), USER="lynx_mock")
            args = ["bash", str(REPO / "examples/lynx/submit_analysis_pair.sh"),
                    str(bundle), "a" * 40]
            # An invalid HARD plan must prevent even the SOFT submission.
            missing = hard / "fields3D/openpmd_000701.h5"
            saved = missing.read_bytes()
            missing.unlink()
            failed = subprocess.run(args, capture_output=True, text=True, env=env)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse((root / "submissions.json").exists())
            missing.write_bytes(saved)
            success = subprocess.run(args, capture_output=True, text=True, env=env)
            self.assertEqual(success.returncode, 0, success.stdout + success.stderr)
            rows = read_json(root / "submissions.json")
            self.assertEqual(len(rows), 2)
            self.assertEqual((soft / "analysis_job_id.txt").read_text().strip(), "900001")
            self.assertEqual((hard / "analysis_job_id.txt").read_text().strip(), "900002")
            self.assertIn("e20_900001", (soft / "analysis_output_dir.txt").read_text())
            self.assertEqual(rows[0][-1], str(old))
            self.assertEqual(rows[1][-1], "")


def read_json(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    unittest.main()
