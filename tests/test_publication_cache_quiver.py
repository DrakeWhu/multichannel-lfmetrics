import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import matplotlib.image as mpimg
from matplotlib.axes import Axes
import numpy as np

from lfmetrics.publication_fig9_v3 import write_publication_fig9_snapshot
from test_publication_fig9_v3 import write_particle_file, write_field_file


class CacheQuiverTests(unittest.TestCase):
    def test_cached_frame_preserves_pixels_ids_counts_and_skips_raw_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            particle, field, tracked = root / "p.h5", root / "f.h5", root / "ids.npy"
            ids = write_particle_file(particle)
            write_field_file(field)
            np.save(tracked, np.append(ids[::5], np.uint64(2**63 + 17)))
            options = dict(particle_h5=particle, field_h5=field, tracked_ids_npy=tracked,
                           step=700, case_label="exact cache", max_background_points_per_panel=3,
                           dpi=60)
            reference = write_publication_fig9_snapshot(output_dir=root / "reference", **options)
            first = write_publication_fig9_snapshot(output_dir=root / "cold",
                         particle_cache_dir=root / "cache", **options)
            with patch("lfmetrics.publication_fig9_v3.read_publication_particle_frame",
                       side_effect=AssertionError("Raw particle reader was called")):
                warm = write_publication_fig9_snapshot(output_dir=root / "warm",
                           particle_cache_dir=root / "cache", **options)
            manifests = []
            for result in (reference, first, warm):
                np.testing.assert_array_equal(mpimg.imread(reference.output_png), mpimg.imread(result.output_png))
                manifest = json.loads(Path(result.manifest_json).read_text())
                manifest.pop("performance", None)
                for name in ("output_png", "manifest_json"):
                    manifest["result"].pop(name)
                manifests.append(manifest)
            self.assertEqual(manifests[0], manifests[1])
            self.assertEqual(manifests[0], manifests[2])
            self.assertTrue(json.loads((root / "warm/performance.json").read_text())["cache_hit"])
            with self.assertRaisesRegex(ValueError, "Stale publication cache"):
                write_publication_fig9_snapshot(output_dir=root / "wrong-geometry",
                    particle_cache_dir=root / "cache", **dict(options, transverse_half_width_m=3e-6))
            with h5py.File(particle, "r+") as h5:
                h5.attrs["changed"] = True
            with self.assertRaisesRegex(ValueError, "Stale publication cache"):
                write_publication_fig9_snapshot(output_dir=root / "changed-source",
                    particle_cache_dir=root / "cache", **options)

    def test_circulation_preset_crops_arrows_and_preserves_analytic_azimuthal_direction(self):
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
                    output_dir=root / "visible", step=700, case_label="azimuthal",
                    magnetic_style="circulation", transverse_half_width_m=2e-6, dpi=60)
            (x, y, u, v, magnitude), kwargs = captured[0]
            np.testing.assert_allclose(x * u + y * v, 0, atol=1e-12)
            np.testing.assert_allclose(np.hypot(u, v), np.hypot(u, v).mean(), atol=1e-12)
            self.assertTrue(np.all((x * 1e-6 >= result.x_limits_m[0]) & (x * 1e-6 <= result.x_limits_m[1])))
            self.assertEqual(kwargs["zorder"], 7)
            self.assertEqual(kwargs["scale_units"], "xy")
            manifest = json.loads(Path(result.manifest_json).read_text())
            self.assertEqual(manifest["magnetic_style"]["visible_arrows"], x.size)
            self.assertIn("fixed-length", result.quiver_representation)


if __name__ == "__main__":
    unittest.main()
