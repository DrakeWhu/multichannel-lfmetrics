"""Compare v3 particle preparation against a separate reference source tree.

This synthetic benchmark excludes fields and Matplotlib rendering. It compares
every slab/selection mask, uses no Git executable in worker processes and leaves
no generated HDF5 or arrays outside its temporary directory.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

import h5py
import numpy as np


WORKER = '''
import sys, time, json
import numpy as np
import lfmetrics.publication_particles as pp
from lfmetrics.publication_fig9_v3 import _tracked_frame_mask
start = time.perf_counter()
frame = pp.read_publication_particle_frame(sys.argv[1])
ids = pp.read_tracked_particle_ids(sys.argv[2])
present, missing = _tracked_frame_mask(frame, ids)
selections = []
for plane, coordinate in (("xy", 12e-6), ("xz", 0.), ("yz", 0.)):
    options = dict(plane=plane, coordinate_m=coordinate, slab_half_width_m=.75e-6)
    if hasattr(pp, "_select_particle_plane_with_membership"):
        selection = pp._select_particle_plane_with_membership(frame, present, missing, **options)
    else:
        selection = pp.select_publication_particle_plane(frame, ids, **options)
    selections.append(selection)
elapsed = time.perf_counter() - start
arrays = {}
for index, selection in enumerate(selections):
    for name in ("in_slab_mask", "tracked_mask", "background_mask", "missing_tracked_ids"):
        arrays[f"{index}_{name}"] = getattr(selection, name)
np.savez(sys.argv[3], **arrays)
print(json.dumps({"seconds": elapsed}))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--candidate-src", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.particles < 1 or args.repeats < 1:
        parser.error("particles and repeats must be positive")
    for source in (args.baseline_src, args.candidate_src):
        if not (source / "lfmetrics/publication_fig9_v3.py").is_file():
            parser.error(f"No publication v3 module under {source}")
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        rng = np.random.default_rng(14)
        count = args.particles
        ids = rng.permutation(count).astype(np.uint64) * np.uint64(17) + np.uint64(2**40)
        particle, tracked = root / "particles.h5", root / "ids.npy"
        np.save(tracked, np.append(ids[::1000], np.uint64(2**63 + 17)))
        with h5py.File(particle, "w") as h5:
            iteration = h5.create_group("data/700")
            iteration.attrs["time"] = 1e-13
            iteration.attrs["timeUnitSI"] = 1.
            electrons = iteration.create_group("particles/electrons")
            electrons.create_dataset("id", data=ids)
            electrons.create_dataset("weighting", data=np.ones(count)).attrs["unitSI"] = 1.
            for axis, lower, upper in (("x", -5., 5.), ("y", -5., 5.), ("z", 10., 15.)):
                electrons.create_dataset(
                    "position/" + axis, data=rng.uniform(lower, upper, count)
                ).attrs["unitSI"] = 1e-6
                electrons.create_dataset(
                    "momentum/" + axis, data=np.full(count, 1e-21 if axis == "z" else 0.)
                ).attrs["unitSI"] = 1.
        samples = {"baseline": [], "candidate": []}
        reference = None
        for repeat in range(args.repeats):
            # Alternate order to reduce systematic filesystem-cache advantage.
            sources = [("baseline", args.baseline_src), ("candidate", args.candidate_src)]
            if repeat % 2:
                sources.reverse()
            for label, source in sources:
                output = root / f"{label}_{repeat}.npz"
                env = os.environ.copy()
                env["PYTHONPATH"] = str(source.resolve()) + os.pathsep + env.get("PYTHONPATH", "")
                result = subprocess.run(
                    [sys.executable, "-B", "-c", WORKER, str(particle), str(tracked), str(output)],
                    env=env, text=True, capture_output=True, check=True,
                )
                samples[label].append(json.loads(result.stdout)["seconds"])
                with np.load(output, allow_pickle=False) as arrays:
                    if reference is None:
                        reference = {name: arrays[name].copy() for name in arrays.files}
                    else:
                        assert set(arrays.files) == set(reference)
                        for name, expected in reference.items():
                            np.testing.assert_array_equal(arrays[name], expected)
        print(json.dumps({
            "particles": count, "tracked": len(ids[::1000]) + 1,
            "seconds": samples,
            "median_speedup": statistics.median(samples["baseline"]) / statistics.median(samples["candidate"]),
            "all_plane_masks_identical": True,
            "scope": "Synthetic local particle preparation; excludes fields and rendering.",
        }, indent=2))


if __name__ == "__main__":
    main()
