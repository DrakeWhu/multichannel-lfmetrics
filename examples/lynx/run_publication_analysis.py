#!/usr/bin/env python3
"""LYNX full analysis or restart from completed publication products.

Git validation runs on the login node. Each heavy CLI stage runs in a separate
process so its arrays are released before starting the frame worker pool.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys


def read_json(path):
    return json.loads(Path(path).read_text())


def frame_files(run, directory):
    files = {}
    for path in (run / directory).glob("*.h5"):
        match = re.search(r"(\d+)\.h5$", path.name)
        if not match or int(match[1]) in files:
            raise ValueError(f"Missing or duplicate step: {path}")
        files[int(match[1])] = path
    return files


def make_plan(run, reuse=None):
    run = Path(run).resolve()
    if not (run / "SIM_DONE.json").is_file():
        raise ValueError(f"Simulation completion marker missing: {run}")
    resolved = read_json(run / "resolved_parameters.json")
    if resolved["run_mode"] not in {"production", "reference"}:
        raise ValueError("Analysis requires a complete production/reference run")
    context = dict(line.split("=", 1) for line in
                   (run / "context.txt").read_text().splitlines() if "=" in line)
    settings = {"soft_i022_c003": (20, "SOFT i022 c003"),
                "hard_i017_c000": (100, "HARD i017 c000")}
    threshold, label = settings[context["case"]]
    steps = resolved["expected_snapshot_steps"]
    if (not steps or any(type(step) is not int or step < 0 for step in steps)
            or steps != sorted(set(steps)) or steps[-1] != resolved["max_steps"]):
        raise ValueError("Invalid expected snapshot steps")
    particles = frame_files(run, "3D")
    fields = frame_files(run, "fields3D")
    if set(particles) != set(steps) or set(fields) != set(steps):
        raise ValueError("Diagnostic files do not match expected snapshot steps")
    completed = []
    reuse = Path(reuse).resolve() if reuse is not None else None
    if reuse is not None:
        required = ["particle_summary_e5.csv", "plots_e5/electrons",
                    "selection/final_bunch_ids.npy", "selection/final_bunch_state.npz",
                    "selection/selection_summary.json", "backtracking/bunch_trajectories.npz",
                    "backtracking/particle_origin.csv", "backtracking/frame_summary.csv",
                    "backtracking/tracking_summary.json"]
        for name in required:
            if not (reuse / name).exists():
                raise FileNotFoundError(reuse / name)
        selection = read_json(reuse / "selection/selection_summary.json")
        tracking = read_json(reuse / "backtracking/tracking_summary.json")
        if (selection["energy_threshold_MeV"] != threshold
                or selection["forward_only"] is not True
                or selection["species"] != "electrons"
                or selection["source_step"] != steps[-1]
                or Path(selection["source_h5"]).resolve() != particles[steps[-1]].resolve()
                or tracking["steps"] != steps
                or tracking["all_final_ids_present_at_final_step"] is not True):
            raise ValueError("Reused selection/tracking does not match this run")
        for step in steps:
            folder = reuse / "fig9" / f"step_{step:06d}"
            manifest = folder / "manifest.json"
            png = folder / f"fig9_like_step{step:06d}.png"
            if manifest.is_file() and png.is_file() and png.stat().st_size:
                result = read_json(manifest)["result"]
                if (result["step"] != step
                        or Path(result["tracked_ids_npy"]).resolve()
                        != (reuse / "selection/final_bunch_ids.npy").resolve()
                        or Path(result["particle_h5"]).resolve() != particles[step].resolve()
                        or Path(result["field_h5"]).resolve() != fields[step].resolve()):
                    raise ValueError(f"Reused figure does not match its sources: {manifest}")
                completed.append(step)
    return {"run": str(run), "case": context["case"], "threshold_MeV": threshold,
            "case_label": f"{label}, E>={threshold} MeV", "steps": steps,
            "final_particle_h5": str(particles[steps[-1]]),
            "reuse": None if reuse is None else str(reuse),
            "reused_steps": completed,
            "pending_steps": [step for step in steps if step not in completed]}


def call_cli(arguments):
    print("[LYNX] stage=" + arguments[0], flush=True)
    subprocess.run([sys.executable, "-B", "-m", "lfmetrics.cli", *arguments], check=True)


def execute(plan, output, proof_path, source_sha, workers=2,
            magnetic_style="legacy", particle_cache_dir=None):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    proof = read_json(proof_path)
    repo = Path(__file__).resolve().parents[2]
    if (proof["analysis_sha"] != source_sha
            or re.fullmatch(r"[0-9a-f]{40}", source_sha) is None
            or proof["tracked_files_clean"] is not True
            or Path(proof["analysis_repo"]).resolve() != repo):
        raise ValueError("Login source validation does not match this runner")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "analysis_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    run = plan["run"]
    if plan["reuse"] is not None:
        original = Path(plan["reuse"])
        for name in ("plots_e5", "particle_summary_e5.csv", "selection", "backtracking"):
            (output / name).symlink_to(original / name)
    else:
        call_cli(["analyze-case", run, "--species", "electrons", "--diagnostics-dir", "3D",
                  "--energy-threshold-MeV", "5", "--spectrum-min-energy-MeV", "5",
                  "--output", str(output / "particle_summary_e5.csv"),
                  "--plots-dir", str(output / "plots_e5")])
        call_cli(["select-final-bunch", plan["final_particle_h5"], "--species", "electrons",
                  "--energy-threshold-MeV", str(plan["threshold_MeV"]),
                  "--output-dir", str(output / "selection")])
        call_cli(["backtrack-bunch", run, "--ids", str(output / "selection/final_bunch_ids.npy"),
                  "--species", "electrons", "--diagnostics-dir", "3D",
                  "--output-dir", str(output / "backtracking"), "--workers", str(workers)])
    reports = []
    render_options = ["--magnetic-style", magnetic_style]
    if particle_cache_dir is not None:
        render_options += ["--particle-cache-dir", str(particle_cache_dir)]
    if plan["pending_steps"]:
        call_cli(["render-publication-frames", run,
                  "--ids", str(output / "selection/final_bunch_ids.npy"),
                  "--output-dir", str(output / "fig9_new"),
                  "--case-label", plan["case_label"], "--workers", str(workers), *render_options,
                  "--steps", *map(str, plan["pending_steps"])])
        reports = read_json(output / "fig9_new/batch_summary.json")["frames"]
        if sorted(item["step"] for item in reports) != plan["pending_steps"]:
            raise ValueError("Incomplete frame batch")
    gallery = output / "fig9"
    gallery.mkdir()
    index = []
    for step in plan["reused_steps"]:
        folder = Path(plan["reuse"]) / "fig9" / f"step_{step:06d}"
        (gallery / folder.name).symlink_to(folder)
        index.append({"step": step, "status": "reused", "source": str(folder)})
    for report in reports:
        if report["status"] == "rendered":
            folder = output / "fig9_new" / f"step_{report['step']:06d}"
            if not (folder / "manifest.json").is_file() or not Path(report["result"]["output_png"]).is_file():
                raise FileNotFoundError(f"Missing rendered figure: {folder}")
            (gallery / folder.name).symlink_to(folder)
        elif report["status"] != "absent":
            raise ValueError(f"Unexpected frame status: {report}")
        index.append(report)
    (output / "analysis_provenance.json").write_text(json.dumps({
        "status": "PASS", "analysis_sha": source_sha, "analysis_repo": str(repo),
        "source_validation": str(proof_path), "plan": plan, "workers": workers,
        "magnetic_style": magnetic_style,
        "particle_cache_dir": None if particle_cache_dir is None else str(Path(particle_cache_dir).resolve()),
        "reused_products_directory": plan["reuse"],
        "note": "Reused products retain their original manifests and source paths.",
        "frames": sorted(index, key=lambda item: item["step"]),
    }, indent=2) + "\n")
    print(f"[LYNX] ANALYSIS_PASS output={output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-validation", type=Path)
    parser.add_argument("--source-sha")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rerender", action="store_true", help="Render all figures again, reusing analysis products")
    parser.add_argument("--magnetic-style", choices=("legacy", "circulation", "filtered"), default="legacy")
    parser.add_argument("--particle-cache-dir", type=Path)
    args = parser.parse_args()
    plan = make_plan(args.run, args.reuse)
    if args.rerender:
        plan["reused_steps"] = []
        plan["pending_steps"] = list(plan["steps"])
    print(json.dumps(plan, indent=2), flush=True)
    if not args.plan:
        if None in (args.output, args.source_validation, args.source_sha):
            parser.error("execution requires --output, --source-validation and --source-sha")
        execute(plan, args.output, args.source_validation, args.source_sha, args.workers,
                args.magnetic_style, args.particle_cache_dir)


if __name__ == "__main__":
    main()