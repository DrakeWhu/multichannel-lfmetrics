#!/usr/bin/env bash
# Replot one completed analysis, preserving its selection, tracking and originals.
set -Eeuo pipefail
BUNDLE=$(cd "${1:?Missing bundle}" && pwd -P)
EXPECTED="${2:?Missing expected source SHA}"
CASE="${3:?Missing soft or hard}"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
case "$CASE" in
    soft) CASE_ID=soft_i022_c003; THRESHOLD=20 ;;
    hard) CASE_ID=hard_i017_c000; THRESHOLD=100 ;;
    *) printf 'Expected soft or hard\n' >&2; exit 1 ;;
esac
[[ "$(git -C "$REPO" rev-parse HEAD)" == "$EXPECTED" ]]
[[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]
RUN=$(cat "$BUNDLE/last_production_${CASE_ID}.txt")
BASE=$(cat "$RUN/analysis_output_dir.txt")
if [[ -f "$RUN/analysis_job_id.txt" ]]; then
    OLD=$(cat "$RUN/analysis_job_id.txt")
    ACTIVE=$(squeue -h -u "$USER" -o '%A')
    if grep -qx "$OLD" <<< "$ACTIVE"; then
        printf 'Analysis %s still active; wait for completion before replotting.\n' "$OLD" >&2
        exit 1
    fi
fi
CACHE=$(python3 - "$BASE" <<'PY'
import json
import sys
from pathlib import Path
base = Path(sys.argv[1])
proof = json.loads((base / "analysis_provenance.json").read_text())
assert proof["status"] == "PASS", proof
print(proof.get("particle_cache_dir") or str(base / "particle_cache"))
PY
)
python3 -B "$REPO/examples/lynx/run_publication_analysis.py" "$RUN" --reuse "$BASE" --rerender --plan
bash -n "$REPO/examples/lynx/replot_circulation.sbatch"
mkdir -p "$BUNDLE/provenance"
PROOF=$(mktemp "$BUNDLE/provenance/replot_source_${EXPECTED:0:8}_XXXXXX.json")
python3 - "$PROOF" "$REPO" "$EXPECTED" <<'PY'
import json
import sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "analysis_repo": str(Path(sys.argv[2]).resolve()),
    "analysis_sha": sys.argv[3], "tracked_files_clean": True,
}, indent=2) + "\n")
PY
JOB=$(sbatch --parsable --chdir="$RUN" --job-name="mc_B_${CASE}" \
    --output="$RUN/analysis_%j.out" --error="$RUN/analysis_%j.err" \
    "$REPO/examples/lynx/replot_circulation.sbatch" \
    "$RUN" "$REPO" "$PROOF" "$EXPECTED" "$BASE" "$THRESHOLD" "$CACHE")
JOB=${JOB%%;*}
[[ "$JOB" =~ ^[0-9]+$ ]]
cp -p "$RUN/analysis_output_dir.txt" "$RUN/analysis_output_dir.before_${JOB}.txt"
if [[ -f "$RUN/analysis_job_id.txt" ]]; then
    cp -p "$RUN/analysis_job_id.txt" "$RUN/analysis_job_id.before_${JOB}.txt"
fi
printf '%s\n' "$JOB" > "$RUN/analysis_job_id.txt"
OUT="$RUN/post/publication_${EXPECTED:0:8}_e${THRESHOLD}_${JOB}"
printf '%s\n' "$OUT" > "$RUN/analysis_output_dir.txt"
printf 'JOB=%s\nOUT=%s\nPARTICLE_CACHE=%s\n' "$JOB" "$OUT" "$CACHE"
squeue -u "$USER" -o '%.18i %.20j %.2t %.12M %R'
