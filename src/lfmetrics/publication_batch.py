"""Render independent publication frames with a bounded process pool."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Sequence

from .openpmd_h5 import list_openpmd_h5_files, parse_openpmd_step
from .publication_fig9_v3 import write_publication_fig9_snapshot


def _frame_files(case: Path, directory: str) -> dict[int, Path]:
    result = {}
    for path in list_openpmd_h5_files(case, diagnostics_dir=directory):
        step = parse_openpmd_step(path)
        if step is None or step in result:
            raise ValueError(f"Missing or duplicate diagnostic step: {path}")
        result[step] = path
    return result


def _worker_peak_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _render_frame(options: dict) -> dict:
    started = time.perf_counter()
    try:
        result = write_publication_fig9_snapshot(**options)
        report = {"status": "rendered", "step": result.step,
                  "result": asdict(result)}
        timing_path = Path(result.output_png).parent / "performance.json"
        if timing_path.is_file():
            report["performance"] = json.loads(timing_path.read_text())
    except ValueError as error:
        if str(error) != "None of the tracked final-bunch IDs are present in this frame":
            raise
        report = {"status": "absent", "step": options["step"],
                  "reason": str(error)}
    report["wall_seconds"] = time.perf_counter() - started
    report["worker_peak_rss_bytes"] = _worker_peak_rss_bytes()
    return report


def render_publication_frames(
    case_dir: str | Path,
    tracked_ids_npy: str | Path,
    output_dir: str | Path,
    *,
    case_label: str,
    workers: int = 1,
    steps: Sequence[int] | None = None,
    particle_directory: str = "3D",
    field_directory: str = "fields3D",
    snapshot_options: dict | None = None,
) -> dict:
    """Render synchronized files, opening HDF5 separately in each process.

    Worker count is explicit: callers must request corresponding CPUs and size
    memory from measured worker peaks. No particle arrays or open HDF5 handles
    are sent through the pool. RSS is the process-lifetime peak, not a separate
    simultaneous node peak. Existing output directories are never overwritten.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    case = Path(case_dir).resolve()
    ids = Path(tracked_ids_npy).resolve()
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite publication batch: {output}")
    if not ids.is_file():
        raise FileNotFoundError(ids)
    particles = _frame_files(case, particle_directory)
    fields = _frame_files(case, field_directory)
    if particles.keys() != fields.keys():
        raise ValueError("Particle and field diagnostic steps do not match")
    selected = sorted(particles) if steps is None else list(steps)
    if (not selected or any(isinstance(step, bool) or not isinstance(step, int)
                            for step in selected)
            or len(set(selected)) != len(selected)
            or any(step not in particles for step in selected)):
        raise ValueError("steps must be distinct available diagnostic steps")
    selected.sort()
    extra = dict(snapshot_options or {})
    reserved = {"particle_h5", "field_h5", "tracked_ids_npy", "output_dir",
                "step", "case_label"}
    if reserved.intersection(extra):
        raise ValueError("snapshot_options cannot override frame sources or identity")
    jobs = [dict(
        particle_h5=particles[step], field_h5=fields[step],
        tracked_ids_npy=ids, output_dir=output / f"step_{step:06d}",
        step=step, case_label=case_label, **extra,
    ) for step in selected]
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    reports = []

    def record(report):
        reports.append(report)
        print(f"[lfmetrics] Fig9 step={report['step']} {report['status']} "
              f"wall_seconds={report['wall_seconds']:.3f} "
              f"worker_peak_rss_bytes={report['worker_peak_rss_bytes']}", flush=True)

    if workers == 1:
        for options in jobs:
            record(_render_frame(options))
    else:
        # Spawn prevents workers from inheriting an open HDF5/Matplotlib state.
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_render_frame, options) for options in jobs]
            for future in as_completed(futures):
                record(future.result())
    summary = {
        "schema": "multichannel_publication_fig9_batch_v1",
        "case_dir": str(case), "tracked_ids_npy": str(ids),
        "workers": workers, "wall_seconds": time.perf_counter() - started,
        "frames": sorted(reports, key=lambda item: item["step"]),
        "worker_memory_note": "Process-lifetime RSS peaks; do not sum as a simultaneous node peak.",
    }
    (output / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
