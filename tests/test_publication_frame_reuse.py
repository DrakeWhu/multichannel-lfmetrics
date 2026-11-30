import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from lfmetrics.publication_fig9_v3 import write_publication_fig9_snapshot
from lfmetrics.publication_particles import (
    _select_particle_plane_with_membership,
    read_publication_particle_frame,
    select_publication_particle_plane,
)
from test_publication_fig9_v3 import write_field_file, write_particle_file
from test_publication_particles import write_particle_frame


class PublicationFrameReuseTests(unittest.TestCase):
    def test_v3_checks_full_ids_once_and_reuses_membership_in_three_panels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            particle = root / "particles.h5"
            field = root / "fields.h5"
            tracked_path = root / "ids.npy"
            ids = write_particle_file(particle)
            write_field_file(field)
            tracked = np.append(ids[::5], np.uint64(2**63 + 17))
            np.save(tracked_path, tracked, allow_pickle=False)
            unique, isin = np.unique, np.isin
            full_id_checks = []
            membership_calls = []

            def count_unique(values, *args, **kwargs):
                array = np.asarray(values)
                if array.dtype == np.uint64 and array.shape == ids.shape:
                    full_id_checks.append(1)
                return unique(values, *args, **kwargs)

            def count_isin(elements, test_elements, *args, **kwargs):
                if np.array_equal(elements, ids) or np.array_equal(test_elements, ids):
                    membership_calls.append(1)
                return isin(elements, test_elements, *args, **kwargs)

            with patch("numpy.unique", side_effect=count_unique), patch(
                "numpy.isin", side_effect=count_isin
            ):
                result = write_publication_fig9_snapshot(
                    particle_h5=particle, field_h5=field,
                    tracked_ids_npy=tracked_path, output_dir=root / "figure",
                    step=700, case_label="reuse regression",
                    max_background_points_per_panel=17,
                    quiver_max_arrows_per_axis=5, dpi=60,
                )

            self.assertEqual(len(full_id_checks), 1)
            self.assertEqual(len(membership_calls), 1)
            self.assertEqual(result.n_tracked_present, 16)
            self.assertEqual(result.n_tracked_missing, 1)
            manifest = json.loads(Path(result.manifest_json).read_text())
            self.assertEqual(manifest["missing_tracked_particle_ids"], [2**63 + 17])
            for plane in ("xy", "xz", "yz"):
                self.assertEqual(
                    set(manifest["tracked_particle_ids_plotted"][plane]),
                    set(int(value) for value in ids[::5]),
                )

    def test_reused_membership_preserves_all_plane_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "particles.h5"
            write_particle_frame(path)
            frame = read_publication_particle_frame(path, iteration=300)
        tracked = np.array([20, 40, 50], dtype=np.uint64)
        present = np.array([int(value) in {20, 40, 50} for value in frame.ids])
        missing = np.array([50], dtype=np.uint64)
        for plane, coordinate, half_width in (
            ("xy", 11.5e-6, 1.0e-6),
            ("xz", 0.5e-6, 0.2e-6),
            ("yz", -0.5e-6, 0.5e-6),
        ):
            with self.subTest(plane=plane):
                options = dict(plane=plane, coordinate_m=coordinate,
                               slab_half_width_m=half_width)
                expected = select_publication_particle_plane(frame, tracked, **options)
                actual = _select_particle_plane_with_membership(
                    frame, present, missing, **options
                )
                for name in ("in_slab_mask", "background_mask", "tracked_mask",
                             "tracked_in_frame_mask", "missing_tracked_ids"):
                    np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))

    def test_reader_still_rejects_duplicate_full_frame_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "particles.h5"
            write_particle_frame(path)
            with h5py.File(path, "a") as h5:
                h5["data/300/particles/electrons/id"][-1] = 10
            with self.assertRaisesRegex(ValueError, "not unique"):
                read_publication_particle_frame(path, iteration=300)

    def test_reader_keeps_finite_value_and_weight_validation(self):
        for record, component, value in (
            ("position", "x", np.nan),
            ("momentum", "z", np.inf),
            ("weighting", None, -1.0),
        ):
            with self.subTest(record=record), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "particles.h5"
                write_particle_frame(path)
                with h5py.File(path, "a") as h5:
                    node = h5[f"data/300/particles/electrons/{record}"]
                    if component is not None:
                        node = node[component]
                    node[0] = value
                with self.assertRaises(ValueError):
                    read_publication_particle_frame(path, iteration=300)

    def test_public_selector_revalidates_a_mutated_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "particles.h5"
            write_particle_frame(path)
            frame = read_publication_particle_frame(path, iteration=300)
        frame.ids[-1] = frame.ids[0]
        with self.assertRaisesRegex(ValueError, "unique"):
            select_publication_particle_plane(
                frame, np.array([10], dtype=np.uint64), plane="xy",
                coordinate_m=0.0, slab_half_width_m=1.0,
            )


if __name__ == "__main__":
    unittest.main()
