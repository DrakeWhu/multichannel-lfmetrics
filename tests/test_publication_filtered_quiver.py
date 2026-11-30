import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import h5py
from matplotlib.axes import Axes
import numpy as np
from lfmetrics.publication_fig9_v3 import write_publication_fig9_snapshot
from test_publication_fig9_v3 import write_particle_file, write_field_file


class FilteredQuiverTests(unittest.TestCase):
    def test_magnitude_filter_and_variable_lengths_preserve_directions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            particle, field, tracked = root / "p.h5", root / "f.h5", root / "ids.npy"
            ids = write_particle_file(particle)
            write_field_file(field)
            np.save(tracked, ids[::5])
            with h5py.File(field, "r+") as h5:
                bx, by = h5["data/700/fields/B/x"], h5["data/700/fields/B/y"]
                yy, xx = np.meshgrid(-5 + np.arange(10) + .5, -6 + np.arange(12) + .5, indexing="ij")
                bx[...] = np.broadcast_to(-yy * 1000, bx.shape)
                by[...] = np.broadcast_to(xx * 1000, by.shape)
            captured = []
            original = Axes.quiver
            def capture(ax, *args, **kwargs):
                captured.append((args, kwargs))
                return original(ax, *args, **kwargs)
            with patch.object(Axes, "quiver", capture):
                result = write_publication_fig9_snapshot(
                    particle_h5=particle, field_h5=field, tracked_ids_npy=tracked,
                    output_dir=root / "filtered", step=700, case_label="magnitude filter",
                    magnetic_style="filtered", dpi=60)
            (x, y, u, v, magnitude), kwargs = captured[0]
            mask = np.ma.getmaskarray(u)
            self.assertTrue(mask.any())
            self.assertTrue((~mask).any())
            np.testing.assert_allclose((x*u + y*v).compressed(), 0., atol=1e-12)
            lengths = np.hypot(u, v).compressed()
            self.assertGreater(float(np.ptp(lengths)), 0.)
            self.assertTrue(all(n <= 23 for n in x.shape))
            manifest = json.loads(Path(result.manifest_json).read_text())
            info = manifest["magnetic_style"]
            self.assertEqual(info["name"], "filtered")
            self.assertEqual(info["visible_arrows"], int((~mask).sum()))
            self.assertEqual(info["direction_filter"], "none; visibility depends only on magnitude")
            self.assertIn("slice_annotations", manifest)

    def test_cache_only_mode_never_falls_back_to_the_raw_particle_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = write_particle_file(root / "p.h5")
            write_field_file(root / "f.h5")
            np.save(root / "ids.npy", ids[::5])
            with patch("lfmetrics.publication_fig9_v3.read_publication_particle_frame",
                       side_effect=AssertionError("raw read attempted")):
                with self.assertRaises(FileNotFoundError):
                    write_publication_fig9_snapshot(
                        particle_h5=root / "p.h5", field_h5=root / "f.h5",
                        tracked_ids_npy=root / "ids.npy", output_dir=root / "missing",
                        step=700, case_label="cache required",
                        particle_cache_dir=root / "cache", require_particle_cache=True)
            self.assertFalse((root / "missing").exists())


if __name__ == "__main__":
    unittest.main()
