"""Use two raw readers until every requested display frame has a cache."""
import json
from pathlib import Path
import sys


def choose_workers(run, cache):
    steps = json.loads((Path(run) / "resolved_parameters.json").read_text())["expected_snapshot_steps"]
    if not steps:
        raise ValueError("Empty snapshot schedule")
    paths = [Path(cache) / f"step_{step:06d}.npz" for step in steps]
    return 4 if all(path.is_file() and path.stat().st_size > 0 for path in paths) else 2


if __name__ == "__main__":
    print(choose_workers(sys.argv[1], sys.argv[2]))
