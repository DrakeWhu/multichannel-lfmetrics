"""Exact display-particle cache: all cohort IDs plus deterministic backgrounds.

The first render validates the full raw frame. Cached renders retain every
tracked particle, the same sampled background IDs and their original row order.
Raw file fingerprints and geometry settings must match before a cache is used.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .particles import ParticleData
from .publication_particles import PublicationParticleFrame


def cache_context(paths, geometry):
    sources = []
    for path in paths:
        source = Path(path).resolve()
        stat = source.stat()
        sources.append({"path": str(source), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    return {"schema": "multichannel_display_particles_v1", "sources": sources, "geometry": geometry}


def load_cache(path, context):
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        if metadata["context"] != context:
            raise ValueError(f"Stale publication cache; choose a new cache directory: {path}")
        particles = ParticleData(species=metadata["species"], step=metadata["step"],
                                 **{name: archive[name].copy() for name in (
                                     "x_m", "y_m", "z_m", "px_si", "py_si", "pz_si", "weighting")})
        frame = PublicationParticleFrame(
            source_file=Path(context["sources"][0]["path"]), step=metadata["step"],
            time_s=metadata["time_s"], species=metadata["species"],
            ids=archive["ids"].copy(), particles=particles, energy_MeV=archive["energy_MeV"].copy())
        metadata["background_indices"] = {plane: archive[f"bg_{plane}"].copy()
                                            for plane in ("xy", "xz", "yz")}
    frame.validate()
    return frame, metadata


def save_cache(path, context, frame, indices, counts, backgrounds):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"context": context, "step": frame.step, "time_s": frame.time_s,
                "species": frame.species, "n_electrons_total": frame.size,
                "background_counts": counts}
    arrays = {name: np.asarray(getattr(frame.particles, name))[indices]
              for name in ("x_m", "y_m", "z_m", "px_si", "py_si", "pz_si", "weighting")}
    # No compression: small display arrays should be cheap to write and reload.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            arrays.update({f"bg_{plane}": np.searchsorted(indices, selected)
                           for plane, selected in backgrounds.items()})
            np.savez(handle, metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
                     ids=frame.ids[indices], energy_MeV=frame.energy_MeV[indices], **arrays)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
