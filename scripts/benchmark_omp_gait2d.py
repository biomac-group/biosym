#!/usr/bin/env python3
"""Compare gait2d solve times with IPOPT's OpenMP thread count unset and set to 1.

Run from the repository root:

    uv run python scripts/benchmark_omp_gait2d.py

Each measurement runs in a fresh Python process because OpenMP reads
``OMP_NUM_THREADS`` when its native libraries are initialized.  A trial first
solves ``examples/standing2d.yaml`` and then uses that result as the initial
guess for ``examples/walking2d.yaml``.  Its solution files are written to a
temporary directory, so it does not overwrite ``~/.biosym`` artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
STANDING_CONFIG = REPOSITORY_ROOT / "examples" / "standing2d.yaml"
WALKING_CONFIG = REPOSITORY_ROOT / "examples" / "walking2d.yaml"


def _write_trial_configs(trial_dir: Path) -> tuple[Path, Path]:
    """Create configs whose standing and walking artifacts stay in *trial_dir*."""
    with STANDING_CONFIG.open() as file:
        standing = yaml.safe_load(file)
    with WALKING_CONFIG.open() as file:
        walking = yaml.safe_load(file)

    standing_output = trial_dir / "standing2d.pkl"
    walking_output = trial_dir / "walking2d.pkl"
    standing_settings = standing["collocation"]["settings"]
    walking_settings = walking["collocation"]["settings"]
    standing_settings["output"]["file"] = str(standing_output)
    walking_settings["output"]["file"] = str(walking_output)
    walking["collocation"]["initial_guess"]["file"] = str(standing_output)

    # The benchmark should measure optimization, not dashboard startup.
    walking_settings["enable_logging"] = False
    walking_settings.pop("launch_dashboard", None)

    standing_config = trial_dir / "standing2d.yaml"
    walking_config = trial_dir / "walking2d.yaml"
    with standing_config.open("w") as file:
        yaml.safe_dump(standing, file, sort_keys=False)
    with walking_config.open("w") as file:
        yaml.safe_dump(walking, file, sort_keys=False)
    return standing_config, walking_config


def run_trial(result_path: Path) -> None:
    """Solve standing then walking once, recording IPOPT and end-to-end timings."""
    # Import after the subprocess receives its OMP_NUM_THREADS environment.
    from biosym.ocp.collocation import Collocation  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="biosym-omp-benchmark-") as temp_dir:
        standing_config, walking_config = _write_trial_configs(Path(temp_dir))

        standing = Collocation(str(standing_config))
        standing_solution, standing_timing = _solve_and_measure(standing)

        walking = Collocation(str(walking_config))
        walking_solution, walking_timing = _solve_and_measure(walking)

    result = {
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "standing_seconds": standing_timing["end_to_end_seconds"],
        "walking_seconds": walking_timing["end_to_end_seconds"],
        "total_seconds": standing_timing["end_to_end_seconds"] + walking_timing["end_to_end_seconds"],
        "standing_ipopt_seconds": standing_timing["ipopt_seconds"],
        "walking_ipopt_seconds": walking_timing["ipopt_seconds"],
        "total_ipopt_seconds": standing_timing["ipopt_seconds"] + walking_timing["ipopt_seconds"],
        "standing_iterations": standing_timing["iterations"],
        "walking_iterations": walking_timing["iterations"],
        "total_iterations": standing_timing["iterations"] + walking_timing["iterations"],
        "standing_status": _status_to_text(standing_solution.info.get("status_msg", "unknown")),
        "walking_status": _status_to_text(walking_solution.info.get("status_msg", "unknown")),
    }
    result["standing_ipopt_seconds_per_iteration"] = _seconds_per_iteration(
        result["standing_ipopt_seconds"], result["standing_iterations"]
    )
    result["walking_ipopt_seconds_per_iteration"] = _seconds_per_iteration(
        result["walking_ipopt_seconds"], result["walking_iterations"]
    )
    result["total_ipopt_seconds_per_iteration"] = _seconds_per_iteration(
        result["total_ipopt_seconds"], result["total_iterations"]
    )
    result_path.write_text(json.dumps(result))
    print("\nBenchmark result: " + json.dumps(result))


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.2f} s"


def _status_to_text(status: Any) -> str:
    """Convert IPOPT's byte status message to JSON-safe text."""
    if isinstance(status, bytes):
        return status.decode(errors="replace")
    return str(status)


def _solve_and_measure(collocation: Any) -> tuple[Any, dict[str, float | int]]:
    """Solve a collocation problem while counting IPOPT iterations."""
    iterations = 0
    previous_callback = collocation.problem._iteration_callback

    def count_iterations(*args: Any) -> bool:
        nonlocal iterations
        iterations = max(iterations, int(args[1]))
        return True if previous_callback is None else previous_callback(*args)

    collocation.problem._iteration_callback = count_iterations
    started = time.perf_counter()
    solution = collocation.solve(visualize=False)
    end_to_end_seconds = time.perf_counter() - started
    return solution, {
        "end_to_end_seconds": end_to_end_seconds,
        "ipopt_seconds": float(solution.info["wall_time_solve"]),
        "iterations": iterations,
    }


def _seconds_per_iteration(seconds: float, iterations: int) -> float | None:
    """Return a per-iteration time, or ``None`` for a zero-iteration solve."""
    return seconds / iterations if iterations else None


def _summarize(results: list[dict[str, Any]]) -> dict[str, float]:
    return {
        key: statistics.median(result[key] for result in results)
        for key in (
            "standing_seconds",
            "walking_seconds",
            "total_seconds",
            "standing_ipopt_seconds",
            "walking_ipopt_seconds",
            "total_ipopt_seconds",
            "standing_iterations",
            "walking_iterations",
            "total_iterations",
            "standing_ipopt_seconds_per_iteration",
            "walking_ipopt_seconds_per_iteration",
            "total_ipopt_seconds_per_iteration",
        )
    }


def benchmark(repetitions: int) -> None:
    """Run isolated baseline and OMP=1 trials and print median solve timings."""
    all_results: dict[str, list[dict[str, Any]]] = {"default": [], "OMP_NUM_THREADS=1": []}
    conditions = (("default", None), ("OMP_NUM_THREADS=1", "1"))

    for label, omp_threads in conditions:
        for repetition in range(1, repetitions + 1):
            print(f"\n=== {label}: run {repetition}/{repetitions} ===", flush=True)
            with tempfile.TemporaryDirectory(prefix="biosym-omp-result-") as temp_dir:
                result_path = Path(temp_dir) / "result.json"
                environment = os.environ.copy()
                if omp_threads is None:
                    environment.pop("OMP_NUM_THREADS", None)
                else:
                    environment["OMP_NUM_THREADS"] = omp_threads
                command = [sys.executable, str(Path(__file__).resolve()), "--trial", str(result_path)]
                completed = subprocess.run(command, cwd=REPOSITORY_ROOT, env=environment, check=False)
                if completed.returncode:
                    raise RuntimeError(f"{label} trial failed with exit code {completed.returncode}.")
                all_results[label].append(json.loads(result_path.read_text()))

    summaries = {label: _summarize(results) for label, results in all_results.items()}
    baseline = summaries["default"]
    one_thread = summaries["OMP_NUM_THREADS=1"]
    print("\n=== Median IPOPT timings ===")
    print(f"{'Condition':<20} {'Problem':<10} {'IPOPT':>12} {'Iters':>8} {'IPOPT/iter':>12} {'Solve call':>12}")
    for label in ("default", "OMP_NUM_THREADS=1"):
        timing = summaries[label]
        for problem in ("standing", "walking", "total"):
            print(
                f"{label:<20} {problem:<10} "
                f"{_format_seconds(timing[f'{problem}_ipopt_seconds']):>12} "
                f"{timing[f'{problem}_iterations']:>8.0f} "
                f"{_format_seconds(timing[f'{problem}_ipopt_seconds_per_iteration']):>12} "
                f"{_format_seconds(timing[f'{problem}_seconds']):>12}"
            )

    change = (
        100 * (baseline["total_ipopt_seconds"] - one_thread["total_ipopt_seconds"]) / baseline["total_ipopt_seconds"]
    )
    if change > 0:
        verdict = f"OMP_NUM_THREADS=1 was {change:.1f}% faster on median total IPOPT solve time."
    elif change < 0:
        verdict = f"OMP_NUM_THREADS=1 was {-change:.1f}% slower on median total IPOPT solve time."
    else:
        verdict = "Both settings had the same median total IPOPT solve time."
    print(verdict)


def parse_args() -> argparse.Namespace:
    """Parse the benchmark command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Independent trials per thread setting (default: 1).",
    )
    parser.add_argument("--trial", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    return args


def main() -> None:
    """Run one worker trial or the two-condition benchmark."""
    args = parse_args()
    if args.trial:
        run_trial(args.trial)
    else:
        benchmark(args.repetitions)


if __name__ == "__main__":
    main()
