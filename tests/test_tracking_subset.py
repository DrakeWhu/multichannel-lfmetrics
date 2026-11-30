from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from lfmetrics.openpmd_h5 import read_particles_from_h5
from lfmetrics.tracking import backtrack_particle_ids
from lfmetrics.tracking_frame import read_tracked_frame
from test_tracking import write_frame


class TrackingSubsetTests(unittest.TestCase):
    def test_selected_hyperslabs_match_full_reader_with_offsets_and_scalar_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "openpmd_000200.h5"
            write_frame(path, 200, [91, 4, 17, 2, 49, 33], [2, 3, 4, 5, 6, 7], np.arange(6))
            with h5py.File(path, "r+") as h5:
                group = h5["data/200/particles/electrons"]
                offsets = group.create_group("positionOffset")
                offsets.create_group("x").attrs.update({"value": 3., "unitSI": 1e-6})
                offsets.create_dataset("y", data=np.arange(6)).attrs["unitSI"] = 2e-6
                values = group["weighting"][...]
                del group["weighting"]
                group.create_dataset("weighting/SCALAR", data=values).attrs["unitSI"] = 4.
            full = read_particles_from_h5(path)
            targets = np.array([2, 17, 33, 2**63 + 1], dtype=np.uint64)
            selected = read_tracked_frame(path, targets, block_size=2)
            self.assertEqual(selected["target_index"].tolist(), [1, 0, 2])
            for name, values in selected["values"].items():
                if name != "energy_MeV":
                    np.testing.assert_array_equal(values, getattr(full, name)[[2, 3, 5]])
            # Duplicate IDs outside the selected cohort remain an error.
            with h5py.File(path, "r+") as h5:
                h5["data/200/particles/electrons/id"][4] = 91
            with self.assertRaisesRegex(ValueError, "not unique"):
                read_tracked_frame(path, targets, block_size=2)

    def test_serial_and_spawned_tracking_are_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "3D").mkdir()
            write_frame(root / "3D/openpmd_000100.h5", 100, [91, 4], [2, 3], [1, 2])
            write_frame(root / "3D/openpmd_000200.h5", 200, [33, 4, 91], [5, 6, 7], [3, 4, 5])
            first = backtrack_particle_ids(root, np.array([91, 33], dtype=np.uint64), workers=1, read_block_size=2)
            second = backtrack_particle_ids(root, np.array([91, 33], dtype=np.uint64), workers=2, read_block_size=2)
            for name, values in asdict(first).items():
                np.testing.assert_array_equal(values, getattr(second, name))
            for workers in (0, True, -1):
                with self.assertRaises(ValueError):
                    backtrack_particle_ids(root, first.ids, workers=workers)


if __name__ == "__main__":
    unittest.main()
