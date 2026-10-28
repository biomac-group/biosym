#!/usr/bin/env python3
"""Manual constraint scaling and Jacobian checks (independent of IPOPT derivative_test).

Usage examples:
  python scripts/manual_constraint_check.py --config dorschky_demo/configs/standing2d.yaml
  BIOSYM_JAX_ENABLE_X64=1 python scripts/manual_constraint_check.py --config dorschky_demo/configs/standing2d.yaml --eps 1e-6,1e-7,1e-8
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

import numpy as np

from biosym.ocp import collocation


@dataclass
class ColumnCheckResult:
    eps: float
    ncols: int
    rel_l2_median: float
    rel_l2_p95: float
    rel_l2_max: float


@dataclass
class DirectionCheckResult:
    eps: float
    ndirs: int
    rel_l2_median: float
    rel_l2_p95: float
    rel_l2_max: float


def _parse_eps(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _constraint_scaling_report(ocp) -> None:
    x0 = np.asarray(ocp.x0)
    states, globals_ = collocation.utils.x_to_states_dict(
        x0,
        ocp.initial_guess_states,
        ocp.initial_guess_globals if ocp.settings["nnodes"] > 1 else None,
    )

    cons = ocp.problem.cons
    print("\nConstraint scaling at x0")
    print("------------------------")

    all_weighted_abs = []
    for con, weight in zip(cons._constraints, cons.weights):
        name = con._get_info().get("name", con.__class__.__name__)
        raw = np.atleast_1d(np.asarray(con.get_confun()(states, globals_)))
        weighted = np.atleast_1d(raw * float(weight))
        all_weighted_abs.extend(np.abs(weighted).tolist())

        raw_abs = np.abs(raw)
        w_abs = np.abs(weighted)
        print(
            f"{name:20s} weight={float(weight):.3e} "
            f"raw[max]={raw_abs.max():.3e} raw[p95]={np.percentile(raw_abs, 95):.3e} "
            f"weighted[max]={w_abs.max():.3e} weighted[p95]={np.percentile(w_abs, 95):.3e}"
        )

    if all_weighted_abs:
        all_weighted_abs = np.asarray(all_weighted_abs)
        print(
            "weighted residual spread: "
            f"min={all_weighted_abs.min():.3e} median={np.median(all_weighted_abs):.3e} "
            f"p95={np.percentile(all_weighted_abs, 95):.3e} max={all_weighted_abs.max():.3e}"
        )


def _build_sparse_jacobian_columns(rows: np.ndarray, cols: np.ndarray, data: np.ndarray, nvar: int):
    by_col_rows: list[np.ndarray] = []
    by_col_data: list[np.ndarray] = []
    for j in range(nvar):
        mask = cols == j
        by_col_rows.append(rows[mask])
        by_col_data.append(data[mask])
    return by_col_rows, by_col_data


def _column_fd_test(ocp, eps_values: list[float], ncols: int, seed: int) -> list[ColumnCheckResult]:
    rng = np.random.default_rng(seed)
    x0 = np.asarray(ocp.x0)
    nvar = x0.size
    c0 = np.asarray(ocp.problem.constraints(x0))

    rows, cols, data = ocp.problem.cons.jacobian(
        *collocation.utils.x_to_states_dict(
            x0,
            ocp.initial_guess_states,
            ocp.initial_guess_globals if ocp.settings["nnodes"] > 1 else None,
        )
    )
    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)
    data = np.asarray(data, dtype=float)
    by_col_rows, by_col_data = _build_sparse_jacobian_columns(rows, cols, data, nvar)

    sample_cols = rng.choice(nvar, size=min(ncols, nvar), replace=False)

    results = []
    for eps in eps_values:
        rel_errors = []
        for j in sample_cols:
            x_plus = x0.copy()
            x_minus = x0.copy()
            x_plus[j] += eps
            x_minus[j] -= eps

            c_plus = np.asarray(ocp.problem.constraints(x_plus))
            c_minus = np.asarray(ocp.problem.constraints(x_minus))
            fd_col = (c_plus - c_minus) / (2.0 * eps)

            ana_col = np.zeros_like(c0)
            ana_col[by_col_rows[j]] = by_col_data[j]

            denom = max(np.linalg.norm(fd_col), np.linalg.norm(ana_col), 1e-12)
            rel = np.linalg.norm(fd_col - ana_col) / denom
            rel_errors.append(rel)

        rel_errors = np.asarray(rel_errors)
        results.append(
            ColumnCheckResult(
                eps=eps,
                ncols=len(sample_cols),
                rel_l2_median=float(np.median(rel_errors)),
                rel_l2_p95=float(np.percentile(rel_errors, 95)),
                rel_l2_max=float(np.max(rel_errors)),
            )
        )
    return results


def _directional_fd_test(ocp, eps_values: list[float], ndirs: int, seed: int) -> list[DirectionCheckResult]:
    rng = np.random.default_rng(seed + 1)
    x0 = np.asarray(ocp.x0)
    nvar = x0.size
    c0 = np.asarray(ocp.problem.constraints(x0))

    states, globals_ = collocation.utils.x_to_states_dict(
        x0,
        ocp.initial_guess_states,
        ocp.initial_guess_globals if ocp.settings["nnodes"] > 1 else None,
    )
    rows, cols, data = ocp.problem.cons.jacobian(states, globals_)
    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)
    data = np.asarray(data, dtype=float)

    results = []
    for eps in eps_values:
        rel_errors = []
        for _ in range(ndirs):
            v = rng.standard_normal(nvar)
            v /= np.linalg.norm(v) + 1e-12

            jv = np.zeros_like(c0)
            np.add.at(jv, rows, data * v[cols])

            c_plus = np.asarray(ocp.problem.constraints(x0 + eps * v))
            c_minus = np.asarray(ocp.problem.constraints(x0 - eps * v))
            fd = (c_plus - c_minus) / (2.0 * eps)

            denom = max(np.linalg.norm(fd), np.linalg.norm(jv), 1e-12)
            rel_errors.append(np.linalg.norm(fd - jv) / denom)

        rel_errors = np.asarray(rel_errors)
        results.append(
            DirectionCheckResult(
                eps=eps,
                ndirs=ndirs,
                rel_l2_median=float(np.median(rel_errors)),
                rel_l2_p95=float(np.percentile(rel_errors, 95)),
                rel_l2_max=float(np.max(rel_errors)),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual finite-difference checks for constraints/Jacobian.")
    parser.add_argument("--config", required=True, help="Path to collocation YAML config.")
    parser.add_argument("--eps", default="1e-4,1e-5,1e-6", help="Comma-separated finite-difference eps values.")
    parser.add_argument("--ncols", type=int, default=32, help="Number of random columns for per-column FD check.")
    parser.add_argument("--ndirs", type=int, default=16, help="Number of random directions for directional FD check.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--force-rebuild", action="store_true", help="Force model rebuild (bypass cached model pickle).")
    args = parser.parse_args()

    eps_values = _parse_eps(args.eps)

    print("Manual constraint diagnostics")
    print("============================")
    print(f"config: {os.path.abspath(args.config)}")
    print(f"x64  : {bool(collocation.jax.config.read('jax_enable_x64'))}")
    print(f"eps  : {eps_values}")
    print(f"rebuild model: {args.force_rebuild}")

    ocp = collocation.Collocation(args.config, force_rebuild=args.force_rebuild)

    _constraint_scaling_report(ocp)

    col_results = _column_fd_test(ocp, eps_values, args.ncols, args.seed)
    dir_results = _directional_fd_test(ocp, eps_values, args.ndirs, args.seed)

    print("\nPer-column FD check (weighted constraints)")
    print("-------------------------------------------")
    for r in col_results:
        print(
            f"eps={r.eps:.1e} ncols={r.ncols:3d} "
            f"relL2 median={r.rel_l2_median:.3e} p95={r.rel_l2_p95:.3e} max={r.rel_l2_max:.3e}"
        )

    print("\nDirectional FD check (weighted constraints)")
    print("--------------------------------------------")
    for r in dir_results:
        print(
            f"eps={r.eps:.1e} ndirs={r.ndirs:3d} "
            f"relL2 median={r.rel_l2_median:.3e} p95={r.rel_l2_p95:.3e} max={r.rel_l2_max:.3e}"
        )


if __name__ == "__main__":
    main()
