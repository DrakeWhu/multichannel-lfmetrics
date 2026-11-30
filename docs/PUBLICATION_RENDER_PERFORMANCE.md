# Publication frame rendering performance

For the next iteration (selected-state parallel tracking, exact display caches
and the visible-window magnetic preset), see
[PUBLICATION_CACHE_AND_CIRCULATION.md](PUBLICATION_CACHE_AND_CIRCULATION.md).

The reference implementation is commit
`0faa395158cebeb063fcfcb320894a63e5e2a11a` on
`publication-field-visualization`. Keep the running LYNX checkout pinned to that
commit; evaluate this candidate in a separate checkout and output directory.

## What changes

The v3 renderer previously checked full-frame ID uniqueness eight times and
performed eight membership operations per frame. It now checks global uniqueness
once in the HDF5 ID reader, validates the other arrays, and reuses the same
membership and missing-ID arrays for the three panel selections. There is no
long-lived validation cache: public selectors still validate caller-supplied or
mutated frames. Duplicate IDs, invalid weights and non-finite arrays are rejected.

The sampling, cohort, slab cuts, centering, field interpolation, colors and figure
layout are unchanged. This does not change the final-bunch selection or backtracking
algorithm, and it does not implement a streaming particle reader yet.

`render-publication-frames` adds explicit bounded multiprocessing over independent
frames. Each spawned worker opens its own HDF5 files; arrays and HDF5 handles are
not sent through the process pool. Its default is one worker. Missing final-bunch
IDs are recorded as `absent`, without selecting replacement particles. A final
`batch_summary.json` records per-frame wall time and worker-lifetime peak RSS.
RSS peaks are not simultaneous node memory measurements.

## Validation

- The existing 101 tests pass, and the expanded suite passes 111 tests.
- The optimized v3 PNG matches the reference PNG pixel for pixel on a synthetic
  HDF5 fixture. Complete manifests match after excluding the two output paths.
- Serial and two-process rendering produce identical PNG pixels and manifests.
- The CLI is tested end to end with spawned workers, not just imported.

A local synthetic benchmark with 1,000,000 shuffled IDs and 1,001 tracked IDs
measured a median particle-preparation time of 2.938 s before and 0.495 s after
(5.94x). All slab, tracked and background masks were identical. These measurements
exclude field loading and plotting and are not a LYNX speedup claim. Reproduce on
two separate source checkouts using:

```bash
python -B benchmarks/benchmark_publication_preparation.py \
  --baseline-src /path/to/reference/src \
  --candidate-src /path/to/candidate/src \
  --particles 1000000 --repeats 3
```

## LYNX trial using the existing final selection

Activate the established `multichannel_lfmetrics_lynx.sh` environment and prepend
the candidate checkout's `src` to `PYTHONPATH`. Verify its source commit on login;
the rendering command does not invoke Git on compute nodes.

First render a previously completed frame with one worker, in a new directory:

```bash
python -B -m lfmetrics.cli render-publication-frames "$RUN" \
  --ids "$RUN/post/publication_0faa3951_e20/selection/final_bunch_ids.npy" \
  --output-dir "$RUN/post/fig9_candidate_single" \
  --case-label 'SOFT i022 c003, E>=20 MeV' \
  --workers 1 --steps 1200
```

Compare its PNG pixels and manifest with the completed reference frame; exclude
only `result.output_png` and `result.manifest_json` when comparing manifests.
Record its wall time and RSS from `batch_summary.json`.

Then compare serial and two-worker processing of the same two frames, each in a
new output directory. Match Slurm CPUs to the worker count and keep BLAS/OpenMP
threads at one per worker. Start with two workers and size the memory request
from measured worker peaks plus headroom. A single 55 GiB RSS observation is not
a bound for every frame, and memory/network bandwidth can limit scaling.

Do not change a running checkout or point candidate renders at the reference
output directory. Existing spectra, phase spaces, final IDs and trajectories can
be reused; they need not be recomputed to benchmark rendering.

WarpX/openPMD reference:
https://warpx.readthedocs.io/en/26.03/dataanalysis/openpmd.html

## LYNX production restart

`examples/lynx/submit_analysis_pair.sh BUNDLE EXPECTED_SHA` validates both run
plans and the pinned checkout on login, then submits the two established cases.
It uses `multichannel_lfmetrics_lynx.sh`, novas04 exclusively, 300 GiB, and two
CPUs for two independent frame workers. The two jobs therefore run sequentially.
Git is never called on a compute node. The existing BLAKE2 installation issue is
not changed by this launcher.

SOFT reuses completed spectra, final IDs and backtracking from
`post/publication_0faa3951_e20`. Completed figures require both a PNG and matching
manifest; an interrupted frame is rendered again in the new output directory.
HARD starts the full pipeline. Heavy preparation stages run in separate processes
before the frame pool, so their arrays are released between stages.

Each job has a new `publication_SHA8_eTHRESHOLD_JOBID` directory and a unified
`fig9` gallery containing links to old and new figures. Reused products retain
their original manifests. Keep the original SOFT directory: the new gallery,
selection and backtracking link to it. An `analysis_plan.json` records the work;
`analysis_provenance.json` with `status: PASS` is written only after completion.
`RUN/analysis_output_dir.txt` records the new output directory. Existing source
validation, old logs and previous job IDs are retained.

The LYNX trial at step 1200 measured 224.535 s and 24.235 GiB worker peak RSS.
Its PNG pixels and manifest matched the original (excluding the output paths).
The original interval between manifests was about 1265 s; the approximate 5.6x
comparison used different nodes. Two-worker throughput still needs measuring on
the real cases.

Three additional restart tests exercise the full CLI pipeline, two spawned
workers, partial and complete reuse, mismatched source/selection rejection, and
pair submission with mocked Slurm. Both run plans must pass before either job is
submitted. The renderer and its LYNX-validated settings are unchanged.
