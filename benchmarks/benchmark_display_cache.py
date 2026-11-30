"""Synthetic cold/warm display-cache timing, with exact PNG/manifest comparison.

Uses the repository's small Cartesian field fixture; no plasma-physics result is
inferred. Temporary files are removed. The real LYNX cold render still needs to
read and validate its complete raw particle frame once.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import h5py
import matplotlib.image as mpimg
import numpy as np

from lfmetrics.publication_fig9_v3 import write_publication_fig9_snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_publication_fig9_v3 import write_field_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=1_000_000)
    parser.add_argument("--max-background", type=int, default=2000)
    args = parser.parse_args()
    if args.particles < 1:
        parser.error("particles must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        particle, field, tracked = root / "particles.h5", root / "fields.h5", root / "ids.npy"
        rng = np.random.default_rng(14)
        ids = rng.permutation(args.particles).astype(np.uint64) * np.uint64(17) + np.uint64(2**40)
        np.save(tracked, ids[::1000])
        with h5py.File(particle, "w") as h5:
            iteration = h5.create_group("data/700")
            iteration.attrs.update({"time": 9.2e-14, "timeUnitSI": 1.})
            electrons = iteration.create_group("particles/electrons")
            electrons.create_dataset("id", data=ids)
            electrons.create_dataset("weighting", data=np.ones(ids.size)).attrs["unitSI"] = 1.
            for axis, lower, upper in (("x", -5., 5.), ("y", -5., 5.), ("z", 10., 15.)):
                electrons.create_dataset("position/" + axis, data=rng.uniform(lower, upper, ids.size)).attrs["unitSI"] = 1e-6
                electrons.create_dataset("momentum/" + axis, data=np.full(ids.size, 1e-21 if axis == "z" else 0.)).attrs["unitSI"] = 1.
        write_field_file(field)
        results, timings = [], {}
        for label in ("cold", "warm"):
            started = time.perf_counter()
            result = write_publication_fig9_snapshot(
                particle_h5=particle, field_h5=field, tracked_ids_npy=tracked,
                output_dir=root / label, step=700, case_label="Synthetic cache benchmark",
                max_background_points_per_panel=args.max_background,
                particle_cache_dir=root / "cache", magnetic_style="circulation", dpi=100)
            timings[label] = {"wall_seconds": time.perf_counter() - started,
                              **json.loads((root / label / "performance.json").read_text())}
            results.append(result)
        np.testing.assert_array_equal(mpimg.imread(results[0].output_png), mpimg.imread(results[1].output_png))
        manifests = []
        for result in results:
            manifest = json.loads(Path(result.manifest_json).read_text())
            manifest.pop("performance")
            for name in ("output_png", "manifest_json"):
                manifest["result"].pop(name)
            manifests.append(manifest)
        assert manifests[0] == manifests[1]
        print(json.dumps({"particles": ids.size, "timings": timings,
                          "cache_bytes": (root / "cache/step_000700.npz").stat().st_size,
                          "pixels_and_manifests_identical": True,
                          "wall_speedup": timings["cold"]["wall_seconds"] / timings["warm"]["wall_seconds"],
                          "scope": "Local synthetic fixture; not a LYNX speedup measurement."}, indent=2))


if __name__ == "__main__":
    main()
