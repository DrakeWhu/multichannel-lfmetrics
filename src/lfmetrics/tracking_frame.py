"""Read only the requested cohort after validating the complete ID record."""
from __future__ import annotations

from pathlib import Path
import time
import sys

import h5py
import numpy as np

from .beam_metrics import kinetic_energy_MeV
from .openpmd_h5 import _unit_si, last_iteration_key


def _gather(dataset, rows, length, block_size):
    if dataset.shape != (length,):
        raise ValueError(f"Particle component shape {dataset.shape} != {(length,)}")
    result = np.empty(rows.size, dtype=float)
    # Contiguous hyperslabs avoid h5py's expensive long fancy-index selections.
    blocks = rows // block_size
    boundaries = np.r_[0, np.flatnonzero(np.diff(blocks)) + 1, rows.size]
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        if first == last:
            continue
        start = int(blocks[first]) * block_size
        stop = min(start + block_size, length)
        values = np.asarray(dataset[start:stop], dtype=float)
        result[first:last] = values[rows[first:last] - start]
    return result * _unit_si(dataset)


def read_tracked_frame(path, target_ids, species="electrons", block_size=65536):
    # Import here to avoid a module-level cycle with the public tracking API.
    from .tracking import read_particle_ids_from_h5

    started = time.perf_counter()
    step, selected_species, frame_ids, time_s = read_particle_ids_from_h5(path, species=species)
    length = frame_ids.size
    targets, rows = [], []
    for start in range(0, length, 1_000_000):
        chunk = frame_ids[start:start + 1_000_000]
        insertion = np.searchsorted(target_ids, chunk)
        matched = insertion < target_ids.size
        valid = np.flatnonzero(matched)
        matched[valid] = target_ids[insertion[valid]] == chunk[valid]
        selected = np.flatnonzero(matched)
        targets.append(insertion[selected])
        rows.append(selected + start)
    target_index = np.concatenate(targets) if targets else np.empty(0, dtype=np.int64)
    rows = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
    del frame_ids
    values = {}
    with h5py.File(path, "r") as h5:
        key = last_iteration_key(h5)
        group = h5[f"data/{key}/particles/{selected_species}"]
        for record, prefix, suffix in (("position", "", "_m"), ("momentum", "p", "_si")):
            for axis in "xyz":
                array = _gather(group[f"{record}/{axis}"], rows, length, block_size)
                if record == "position" and "positionOffset" in group and axis in group["positionOffset"]:
                    offset = group[f"positionOffset/{axis}"]
                    if isinstance(offset, h5py.Group):
                        raw = np.asarray(offset.attrs["value"], dtype=float)
                        if raw.size != 1:
                            raise ValueError("Constant positionOffset must be scalar")
                        array = array + float(raw.reshape(-1)[0]) * _unit_si(offset)
                    else:
                        array = array + _gather(offset, rows, length, block_size)
                values[f"{prefix}{axis}{suffix}"] = array
        if "weighting" not in group:
            raise ValueError(f"Particle weighting is required for tracking: {path}")
        weighting = group["weighting"]
        if isinstance(weighting, h5py.Group):
            if "SCALAR" not in weighting:
                raise ValueError("Particle weighting requires a SCALAR dataset")
            weighting = weighting["SCALAR"]
        values["weighting"] = _gather(weighting, rows, length, block_size)
    values["energy_MeV"] = kinetic_energy_MeV(values["px_si"], values["py_si"], values["pz_si"])
    try:
        import resource
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                       * (1 if sys.platform == "darwin" else 1024))
    except ImportError:
        peak_rss = None
    return {"step": step, "time_s": time_s, "target_index": target_index, "values": values,
            "wall_seconds": time.perf_counter() - started,
            "worker_peak_rss_bytes": peak_rss}
