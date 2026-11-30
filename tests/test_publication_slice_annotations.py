import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
from matplotlib.figure import Figure
import numpy as np

from lfmetrics.publication_fig9_v3 import write_publication_fig9_snapshot
from test_publication_fig9_v3 import write_field_file, write_particle_file


class SliceAnnotationTests(unittest.TestCase):
    def test_markers_use_effective_plane_for_linear_and_nearest_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            particle, field, tracked = root / "p.h5", root / "f.h5", root / "ids.npy"
            ids = write_particle_file(particle)
            write_field_file(field)
            np.save(tracked, ids[::5])
            with h5py.File(particle, "r+") as h5:
                h5["data/700/particles/electrons/position/z"][...] = 12.2
            for method, expected_z_um in (("linear", 12.2), ("nearest", 12.5)):
                captured = []
                save = Figure.savefig
                def capture(fig, *args, **kwargs):
                    captured.extend(line.get_xdata()[0] for ax in fig.axes for line in ax.lines
                                    if line.get_gid() == "xy-field-cut")
                    return save(fig, *args, **kwargs)
                with patch.object(Figure, "savefig", capture):
                    result = write_publication_fig9_snapshot(
                        particle_h5=particle, field_h5=field, tracked_ids_npy=tracked,
                        output_dir=root / method, step=700, case_label="field cut",
                        magnetic_style="circulation", field_slice_method=method, dpi=60)
                annotations = json.loads(Path(result.manifest_json).read_text())["slice_annotations"]
                self.assertEqual(len(captured), 2)
                np.testing.assert_allclose(captured, [expected_z_um - result.z_front_grid_m * 1e6] * 2)
                self.assertAlmostEqual(annotations["xy"]["actual_coordinate_m"] * 1e6, expected_z_um)
                self.assertAlmostEqual(annotations["xy"]["requested_coordinate_m"] * 1e6, 12.2)
                self.assertEqual(annotations["xy"]["method"], method)
                self.assertEqual(len(annotations["xy"]["source_indices"]), 2 if method == "linear" else 1)
                self.assertIn("not restricted to field plane", annotations["colored_particles"])

    def test_legacy_is_unchanged_and_circulation_markers_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            particle, field, tracked = root / "p.h5", root / "f.h5", root / "ids.npy"
            ids = write_particle_file(particle)
            write_field_file(field)
            np.save(tracked, ids[::5])
            for style in ("legacy", "circulation"):
                result = write_publication_fig9_snapshot(
                    particle_h5=particle, field_h5=field, tracked_ids_npy=tracked,
                    output_dir=root / style, step=700, case_label="unmarked",
                    magnetic_style=style, show_slice_markers=False if style == "circulation" else None,
                    dpi=60)
                self.assertNotIn("slice_annotations", json.loads(Path(result.manifest_json).read_text()))
