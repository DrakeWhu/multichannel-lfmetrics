#!/usr/bin/env bash
# Submit the established SOFT/HARD pair, after validating both plans on login.
set -Eeuo pipefail
BUNDLE=$(cd "${1:?Missing bundle}" && pwd -P)
EXPECTED="${2:?Missing expected source SHA}"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
[[ "$(git -C "$REPO" rev-parse HEAD)" == "$EXPECTED" ]]
[[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]
SOFT=$(cat "$BUNDLE/last_production_soft_i022_c003.txt")
HARD=$(cat "$BUNDLE/last_production_hard_i017_c000.txt")
REUSE="$SOFT/post/publication_0faa3951_e20"
ACTIVE=$(squeue -h -u "$USER" -o '%A')
for RUN in "$SOFT" "$HARD"; do
    if [[ -f "$RUN/analysis_job_id.txt" ]]; then
        OLD=$(cat "$RUN/analysis_job_id.txt")
        if grep -qx "$OLD" <<< "$ACTIVE"; then
            printf 'Analysis job %s still active; no submissions made.\n' "$OLD" >&2
            exit 1
        fi
    fi
done
python3 -B "$REPO/examples/lynx/run_publication_analysis.py" "$SOFT" --reuse "$REUSE" --plan
python3 -B "$REPO/examples/lynx/run_publication_analysis.py" "$HARD" --plan
bash -n "$REPO/examples/lynx/analysis_parallel.sbatch"
mkdir -p "$BUNDLE/provenance"
PROOF=$(mktemp "$BUNDLE/provenance/analysis_source_${EXPECTED:0:8}_XXXXXX.json")
python3 - "$PROOF" "$REPO" "$EXPECTED" <<'PY'
import json
import sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "analysis_repo": str(Path(sys.argv[2]).resolve()),
    "analysis_sha": sys.argv[3], "tracked_files_clean": True,
}, indent=2) + "\n")
PY
submit_case() {
    local task_run="$1" task_name="$2" task_threshold="$3" task_reuse="${4:-}"
    local submitted task_job task_output
    submitted=$(sbatch --parsable --job-name="$task_name" --chdir="$task_run" \
        --output="$task_run/analysis_%j.out" --error="$task_run/analysis_%j.err" \
        "$REPO/examples/lynx/analysis_parallel.sbatch" \
        "$task_run" "$REPO" "$PROOF" "$EXPECTED" "$task_threshold" "$task_reuse")
    task_job=${submitted%%;*}
    [[ "$task_job" =~ ^[0-9]+$ ]]
    if [[ -f "$task_run/analysis_job_id.txt" ]]; then
        cp -p "$task_run/analysis_job_id.txt" "$task_run/analysis_job_id.before_${task_job}.txt"
    fi
    printf '%s\n' "$task_job" > "$task_run/analysis_job_id.txt"
    task_output="$task_run/post/publication_${EXPECTED:0:8}_e${task_threshold}_${task_job}"
    printf '%s\n' "$task_output" > "$task_run/analysis_output_dir.txt"
    printf 'JOB=%s\nRUN=%s\nOUT=%s\n' "$task_job" "$task_run" "$task_output"
}
submit_case "$SOFT" mc_ana_soft_v2 20 "$REUSE"
submit_case "$HARD" mc_ana_hard_v2 100
squeue -u "$USER" -o '%.18i %.20j %.2t %.12M %R'
