# Filtered magnetic quiver and matched-time preview

The fixed-length circulation preset made weak vectors as prominent as strong
ones across the complete panel. The new explicit magnetic_style=filtered
combines visible-window sampling (up to 23 points per axis) with the original
magnitude percentile threshold and nonlinear length rule.

Defaults are percentile 60 for visibility and 99 for the top color scale, with
length proportional to clipped normalized magnitude raised to 1.8. Arrows below
5% of maximum display length are hidden rather than drawn as dots. Directions
are unchanged. The filter uses only |B_perp|, never azimuthal alignment or radius.
Consequently it cannot establish that a field is azimuthal; any non-azimuthal
strong structure remains visible. Arrows use the original layer below the
tracked cohort. Slice labels and dotted cut markers are preserved.

Legacy and fixed-length circulation modes remain available for reproducibility.
The full LYNX replot launcher now chooses filtered style. Display caches do not
change because this is purely a drawing change.

The low-resolution examples supplied for comparison are:
- step 3300, t = 433.67 fs -> refined step 6600;
- step 4200, t = 551.95 fs -> refined step 8400.

Both refined frames already exist. Matching these times does not by itself
guarantee identical field planes or cohort selection across resolutions, but
these examples do not require adding diagnostic dumps.

examples/lynx/submit_filtered_preview.sh BUNDLE EXPECTED_SHA validates the
completed HARD output, checks those two display caches, runs the targeted
quiver tests in the established LYNX environment, and only then submits a
two-CPU, 8 GiB preview on novas01 (the node used for the successful earlier
render benchmark). The renderer is forced into cache-only mode: missing or
stale caches fail before the full raw particle reader can run.

The preview keeps full-analysis pointers unchanged. It writes
RUN/post/quiver_filtered_JOBID, logs RUN/quiver_preview_JOBID.out/.err, and
an export under $HOME/mna_exports/multichannel_hard_quiver_filtered_20261130.tar.gz.
preview_provenance.json says PASS only after both frames render from cache.

New validation tests check variable lengths, magnitude masking, preserved
directions for an analytic azimuthal field, slice annotation retention and
cache-only failure without a raw read. Runtime validation of this patch is
pending execution of those tests in LYNX; it has not been reported as passed
in the development environment.

WarpX/openPMD reference:
https://warpx.readthedocs.io/en/26.03/dataanalysis/openpmd.html
