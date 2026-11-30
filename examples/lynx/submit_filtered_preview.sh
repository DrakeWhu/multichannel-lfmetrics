#!/usr/bin/env bash
# Compare the supplied low-resolution reference times, using display caches.
set -Eeuo pipefail
[[ "$#" -eq 2 ]]
BUNDLE=$(cd "$1" && pwd -P)
EXPECTED="$2"
REPO=$(cd "$(dirname "$0")/../.." && pwd -P)
[[ "$(git -C "$REPO" rev-parse HEAD)" == "$EXPECTED" ]]
[[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]
RUN=$(cat "$BUNDLE/last_production_hard_i017_c000.txt")
BASE=$(cat "$RUN/analysis_output_dir.txt")
CACHE=$(python3 - "$BASE" <<'PY'
import json
import sys
from pathlib import Path
base = Path(sys.argv[1])
report = json.loads((base / "analysis_provenance.json").read_text())
assert report["status"] == "PASS", report
cache = Path(report.get("particle_cache_dir") or base / "particle_cache")
for step in (6600, 8400):
    path = cache / f"step_{step:06d}.npz"
    assert path.is_file() and path.stat().st_size, f"Display cache missing: {path}"
print(cache)
PY
)
bash -n "$REPO/examples/lynx/preview_filtered_quiver.sbatch"
mkdir -p "$BUNDLE/provenance"
PROOF=$(mktemp "$BUNDLE/provenance/filtered_preview_XXXXXX.json")
python3 - "$PROOF" "$REPO" "$EXPECTED" "$BASE" "$CACHE" <<'PY'
import json
import sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "analysis_repo": str(Path(sys.argv[2]).resolve()), "analysis_sha": sys.argv[3],
    "tracked_files_clean": True, "source_analysis": sys.argv[4],
    "particle_cache_dir": sys.argv[5], "steps": [6600, 8400],
}, indent=2) + "\n")
PY
source "$HOME/apps/env/multichannel_lfmetrics_lynx.sh"
export PYTHONPATH="$REPO/src" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest discover -s "$REPO/tests" -p test_publication_filtered_quiver.py
SUBMITTED=$(sbatch --parsable --job-name=mc_B_preview --chdir="$RUN" \
    --output="$RUN/quiver_preview_%j.out" --error="$RUN/quiver_preview_%j.err" \
    "$REPO/examples/lynx/preview_filtered_quiver.sbatch" \
    "$RUN" "$REPO" "$EXPECTED" "$BASE" "$CACHE" "$PROOF")
JOB=$(printf '%s' "$SUBMITTED" | cut -d';' -f1)
[[ "$JOB" =~ ^[0-9]+$ ]]
printf '%s\n' "$JOB" > "$RUN/quiver_preview_job_id.txt"
printf 'PREVIEW_JOB=%s\nOUT=%s/post/quiver_filtered_%s\n' "$JOB" "$RUN" "$JOB"
squeue -u "$USER" -o '%.18i %.20j %.2t %.12M %R'
