# Display cache, selected-state tracking and magnetic circulation

This branch builds on `07dbcc8ede65c3418bd81aa623572e8f72e2891e`.
Existing render defaults remain `magnetic_style=legacy`; the new LYNX replot
launcher explicitly selects `circulation`. Existing running checkouts need no
changes.

## Magnetic representation

The circulation preset samples up to at least 31 grid positions per visible
transverse axis, after cropping to the requested view. It draws every nonzero
sampled vector with a fixed length and its original direction. Inferno color
encodes the physical magnitude, with local percentile color limits. Arrows are
above the particle scatter. This makes directions readable without imposing an
azimuthal field: a non-azimuthal input remains non-azimuthal. The field plane
continues to be the tracked cohort's weighted median z; the manifest records it.

Legacy settings and their output remain reproducible. The new preset records
its sampling, number of visible arrows and direction/color convention in the
manifest. Fixed arrow length carries no magnetic-amplitude information.

## Display-particle cache

### Field-cut markers

The circulation preset now marks the actual transverse field cut with a dotted
vertical line in both longitudinal panels, at
`xi = actual_z_xy - z_front_grid`. Each panel states its plane and actual normal
coordinate. The figure explains that colored particles are a projection of all
present final-cohort IDs, while gray particles come from finite-width slabs about
the requested cohort-median coordinates.

`slice_annotations` in the manifest records requested/actual coordinates,
interpolation method, source cells and interpolation weights. For nearest-cell
sampling, the marker follows the actual selected cell, rather than the requested
median. No particle selection, field cut or cache signature is changed.
`--slice-markers` enables this for legacy figures; `--no-slice-markers` disables
it. Legacy defaults remain unmarked for reproducibility. Existing display caches
can be reused for this style-only change.

### Cache contents

Pass `--particle-cache-dir DIRECTORY` to `render-publication-frames`.
The first render reads and validates the raw frame, then caches every present
tracked particle plus the three deterministic background samples. Full-frame
population counts and the exact background sample ordering are retained.
Neither the final cohort nor its physical cuts are reduced. The cache is
independent of color and magnetic style settings.

Subsequent renders read the small cache and the original field planes. They
avoid the full raw particle reader, global ID sort and large membership search.
PNG pixels and complete selection manifests are identical in legacy mode after
excluding paths and the added performance fields. Source paths, byte sizes,
nanosecond modification times and selection geometry are checked. A stale cache
is rejected; use a new directory if sources or geometry change. It is a generated
accelerator, not a replacement for raw diagnostics. Writes use atomic rename.

`performance.json` records cache hit/miss, preparation and drawing time. The
batch summary includes these measurements, total frame wall time and process
lifetime peak RSS. The peak is not a simultaneous node-memory measurement.

A local synthetic benchmark with 2,000,000 particles and 2,000 background points
per panel measured 1.964 s cold and 0.240 s warm (8.20x overall). Preparation was
1.647 s cold and 0.012 s warm; PNG pixels and manifests matched. This is not a
measured LYNX speedup. Reproduce with the established Python dependencies:

```bash
python -B benchmarks/benchmark_display_cache.py --particles 2000000
```

## Backtracking

`backtrack-bunch --workers N --read-block-size 65536` now validates the entire
ID record, matches the sorted target cohort and gathers states through contiguous
HDF5 slices containing target rows. It does not materialize all particle momenta
and coordinates. Global uniqueness still requires the complete ID array and a
uniqueness calculation; memory is not independent of the raw particle count.
With uniformly scattered targets, slices may still read much of a dataset.

Each worker opens its own HDF5 file and returns only selected states. Frames may
finish out of order; the final trajectory matrix retains sorted frame/ID order.
Units, dataset/constant position offsets, SCALAR weights, missing IDs and final
presence checks are preserved. Duplicate IDs outside the cohort remain an error.
The full LYNX analysis driver passes its worker count to tracking as well as
rendering. Changing an existing completed plot never requires new backtracking.

## LYNX replot

`examples/lynx/submit_replot_circulation.sh BUNDLE EXPECTED_SHA soft` validates
the completed analysis pointed to by `analysis_output_dir.txt` and submits a
four-CPU job on novas04 with the established 300 GiB allocation and
environment. Use `hard` for HARD after its current analysis completes. The job
reuses spectra, final IDs and trajectories, rerenders every figure in a new
directory and creates/reuses the display cache. The first run still pays for
raw preparation. Four-worker real throughput and peak RSS must be measured;
neither fourfold scaling nor the synthetic cache speedup is guaranteed.

The real HARD logs subsequently showed a process-lifetime peak of 112.9 GiB.
Four simultaneous raw readers therefore have no validated margin in 300 GiB.
The launcher now uses **two workers for raw or incomplete caches**, and four
only when every scheduled display frame already has a nonempty cache file.
Cache contents/fingerprints are still validated by the renderer; stale caches
raise an error rather than falling back to four raw readers. Process-lifetime
peaks are not current usage and need not coincide, but this is a conservative
choice based on the new measurement.

Original output/job pointers are saved before updating them. Old figures stay
available for direct comparison. Git validation runs on login, never on compute.
The job waits for novas04 if another exclusive analysis is using it. Its final
`analysis_provenance.json` must say `status: PASS` before export.

Tests cover legacy cache pixel/manifest identity, invalidation, exact cohort
retention, a known azimuthal field, serial/spawned tracking equality, selected
reads with offsets/units and the complete replot CLI with cached workers.

Primary references:

- https://warpx.readthedocs.io/en/26.03/dataanalysis/openpmd.html
- https://docs.h5py.org/en/stable/high/dataset.html#reading-writing-data
