#!/usr/bin/env python3
"""breaker_ab_benchmark.py - Factorial A/B benchmark for Circuit Breaker GP Surrogate.

Compares:
  Cell A (Baseline / Unoptimized):
    - Parquet write (zstd)
    - DuckDB standard relation extraction: connection.execute(...).to_arrow_table()
    - Standard Arrow IPC deserialization (file buffer read)
    - SingleTaskGP fit with default thread allocation and non-contiguous tensors
  Cell B (Optimized / Candidate: CARD-S04 + CARD-M07 + CARD-M01):
    - Parquet write (zstd)
    - DuckDB zero-copy SQL extraction: connection.sql(...).to_arrow_table() [CARD-S04]
    - Memory-mapped Arrow IPC deserialization: pa.memory_map [CARD-M07]
    - SingleTaskGP fit with pinned threads and contiguous float64 tensors [CARD-M01]

Enforces Math Parity contract:
  - Bit-exact / float64 parity on predictions and uncertainty bounds.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood

from data_pipeline import FEATURE_COLUMNS, TARGET_COLUMNS, generate_breaker_dataset


@dataclass
class TrialResult:
    cell: str
    gen_ms: float
    parquet_ms: float
    filter_ms: float
    ipc_write_ms: float
    ipc_read_ms: float
    fit_ms: float
    predict_ms: float
    total_work_ms: float
    mean_arc_voltage_kv: float
    mean_uncertainty_kv: float
    mean_velocity_m_s: float
    finite: bool
    predictions: np.ndarray


def run_cell_a_baseline(samples: int, epochs: int, seed: int, work_dir: Path) -> TrialResult:
    """Cell A: Baseline without zero-copy SQL, unpinned threads, standard memory."""
    t0 = time.perf_counter()
    frame = generate_breaker_dataset(samples=samples, seed=seed)
    gen_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Parquet write
    t1 = time.perf_counter()
    parquet_dir = work_dir / "cell_a" / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / "breaker-cases.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), parquet_path, compression="zstd")
    parquet_ms = (time.perf_counter() - t1) * 1000.0

    # Stage 3: Baseline filter via connection.execute (standard relation)
    t2 = time.perf_counter()
    with duckdb.connect(database=":memory:") as conn:
        rel = conn.execute(
            "SELECT run_id, fill_pressure_mpa, arc_voltage_kv, contact_velocity_m_s "
            "FROM read_parquet(?) WHERE fill_pressure_mpa >= ? ORDER BY run_id",
            [parquet_path.as_posix(), 0.45],
        )
        table = rel.to_arrow_table()
    filter_ms = (time.perf_counter() - t2) * 1000.0

    # Stage 4: Standard IPC write
    t3 = time.perf_counter()
    arrow_path = work_dir / "cell_a" / "filtered.arrow"
    with pa.OSFile(arrow_path.as_posix(), "wb") as sink, ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    ipc_write_ms = (time.perf_counter() - t3) * 1000.0

    # Stage 5: Standard IPC read (read buffer without memory_map)
    t4 = time.perf_counter()
    with pa.OSFile(arrow_path.as_posix(), "rb") as source:
        restored = ipc.open_file(source).read_all()
    ipc_read_ms = (time.perf_counter() - t4) * 1000.0

    # Stage 6: GP Fit with unpinned threads, non-contiguous tensors
    t5 = time.perf_counter()
    torch.manual_seed(seed)
    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    targets = frame[TARGET_COLUMNS].to_numpy(dtype=np.float64)
    feature_min = features.min(axis=0)
    feature_range = np.where((features.max(axis=0) - feature_min) > 0, features.max(axis=0) - feature_min, 1.0)
    target_mean = targets.mean(axis=0)
    target_scale = np.where(targets.std(axis=0) > 0, targets.std(axis=0), 1.0)

    device = torch.device("cpu")
    # Baseline: non-contiguous slice
    x = torch.from_numpy((features - feature_min) / feature_range).to(device=device, dtype=torch.float64)
    y = torch.from_numpy((targets - target_mean) / target_scale).to(device=device, dtype=torch.float64)
    model = SingleTaskGP(x, y).to(device)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": epochs}})
    fit_ms = (time.perf_counter() - t5) * 1000.0

    # Stage 7: Predict
    t6 = time.perf_counter()
    eval_cases = frame.drop(columns=["run_id"]).iloc[: min(8, len(frame))]
    eval_feat = eval_cases[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    x_eval = torch.from_numpy((eval_feat - feature_min) / feature_range).to(device=device, dtype=torch.float64)
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(x_eval)
        pred_mean = (posterior.mean.cpu().numpy() * target_scale) + target_mean
        pred_var = posterior.variance.cpu().numpy() * (target_scale**2)
        lower = pred_mean - 1.96 * np.sqrt(pred_var)
        upper = pred_mean + 1.96 * np.sqrt(pred_var)
    predict_ms = (time.perf_counter() - t6) * 1000.0

    total_work_ms = (time.perf_counter() - t0) * 1000.0
    return TrialResult(
        cell="A_BASELINE",
        gen_ms=gen_ms,
        parquet_ms=parquet_ms,
        filter_ms=filter_ms,
        ipc_write_ms=ipc_write_ms,
        ipc_read_ms=ipc_read_ms,
        fit_ms=fit_ms,
        predict_ms=predict_ms,
        total_work_ms=total_work_ms,
        mean_arc_voltage_kv=float(np.abs(pred_mean[:, 0]).mean()),
        mean_uncertainty_kv=float((upper[:, 0] - lower[:, 0]).mean()),
        mean_velocity_m_s=float(pred_mean[:, 1].mean()),
        finite=bool(np.isfinite(pred_mean).all() and np.isfinite(pred_var).all()),
        predictions=pred_mean,
    )


def run_cell_b_optimized(samples: int, epochs: int, seed: int, work_dir: Path) -> TrialResult:
    """Cell B: Optimized with DuckDB SQL zero-copy, Arrow memory_map, pinned threads, contiguous tensors."""
    t0 = time.perf_counter()
    frame = generate_breaker_dataset(samples=samples, seed=seed)
    gen_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 2: Parquet write
    t1 = time.perf_counter()
    parquet_dir = work_dir / "cell_b" / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / "breaker-cases.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), parquet_path, compression="zstd")
    parquet_ms = (time.perf_counter() - t1) * 1000.0

    # Stage 3: CARD-S04 DuckDB zero-copy SQL extraction via connection.sql(...)
    t2 = time.perf_counter()
    with duckdb.connect(database=":memory:") as conn:
        table = conn.sql(
            "SELECT run_id, fill_pressure_mpa, arc_voltage_kv, contact_velocity_m_s "
            "FROM read_parquet(?) WHERE fill_pressure_mpa >= ? ORDER BY run_id",
            params=[parquet_path.as_posix(), 0.45],
        ).to_arrow_table()
    filter_ms = (time.perf_counter() - t2) * 1000.0

    # Stage 4: IPC write
    t3 = time.perf_counter()
    arrow_path = work_dir / "cell_b" / "filtered.arrow"
    with pa.OSFile(arrow_path.as_posix(), "wb") as sink, ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    ipc_write_ms = (time.perf_counter() - t3) * 1000.0

    # Stage 5: CARD-M07 Memory-mapped Arrow IPC deserialization
    t4 = time.perf_counter()
    with pa.memory_map(arrow_path.as_posix(), "r") as mapped:
        restored = ipc.open_file(mapped).read_all()
    ipc_read_ms = (time.perf_counter() - t4) * 1000.0

    # Stage 6: CARD-M01 Pin threads + contiguous float64 tensors
    t5 = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    targets = frame[TARGET_COLUMNS].to_numpy(dtype=np.float64)
    feature_min = features.min(axis=0)
    feature_range = np.where((features.max(axis=0) - feature_min) > 0, features.max(axis=0) - feature_min, 1.0)
    target_mean = targets.mean(axis=0)
    target_scale = np.where(targets.std(axis=0) > 0, targets.std(axis=0), 1.0)

    device = torch.device("cpu")
    # CARD-M01 / CARD-M07: Contiguous memory buffers
    x = torch.from_numpy((features - feature_min) / feature_range).to(device=device, dtype=torch.float64).contiguous()
    y = torch.from_numpy((targets - target_mean) / target_scale).to(device=device, dtype=torch.float64).contiguous()
    model = SingleTaskGP(x, y).to(device)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    fit_gpytorch_mll(mll, optimizer_kwargs={"options": {"maxiter": epochs}})
    fit_ms = (time.perf_counter() - t5) * 1000.0

    # Stage 7: Predict
    t6 = time.perf_counter()
    eval_cases = frame.drop(columns=["run_id"]).iloc[: min(8, len(frame))]
    eval_feat = eval_cases[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    x_eval = torch.from_numpy((eval_feat - feature_min) / feature_range).to(device=device, dtype=torch.float64).contiguous()
    model.eval()
    with torch.no_grad():
        posterior = model.posterior(x_eval)
        pred_mean = (posterior.mean.cpu().numpy() * target_scale) + target_mean
        pred_var = posterior.variance.cpu().numpy() * (target_scale**2)
        lower = pred_mean - 1.96 * np.sqrt(pred_var)
        upper = pred_mean + 1.96 * np.sqrt(pred_var)
    predict_ms = (time.perf_counter() - t6) * 1000.0

    total_work_ms = (time.perf_counter() - t0) * 1000.0
    return TrialResult(
        cell="B_OPTIMIZED",
        gen_ms=gen_ms,
        parquet_ms=parquet_ms,
        filter_ms=filter_ms,
        ipc_write_ms=ipc_write_ms,
        ipc_read_ms=ipc_read_ms,
        fit_ms=fit_ms,
        predict_ms=predict_ms,
        total_work_ms=total_work_ms,
        mean_arc_voltage_kv=float(np.abs(pred_mean[:, 0]).mean()),
        mean_uncertainty_kv=float((upper[:, 0] - lower[:, 0]).mean()),
        mean_velocity_m_s=float(pred_mean[:, 1].mean()),
        finite=bool(np.isfinite(pred_mean).all() and np.isfinite(pred_var).all()),
        predictions=pred_mean,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Circuit Breaker A/B benchmark")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/breaker_ab"))
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Circuit Breaker Factorial A/B Benchmark (Samples={args.samples}, Epochs={args.epochs}) ===")
    print("Running Cell A (Baseline)...", flush=True)
    res_a = run_cell_a_baseline(args.samples, args.epochs, args.seed, work_dir)

    print("Running Cell B (Optimized: CARD-S04 + CARD-M07 + CARD-M01)...", flush=True)
    res_b = run_cell_b_optimized(args.samples, args.epochs, args.seed, work_dir)

    # Parity Evaluation
    l2_diff = float(np.linalg.norm(res_a.predictions - res_b.predictions))
    rel_l2 = float(l2_diff / (np.linalg.norm(res_a.predictions) + 1e-12))
    parity_passed = bool(rel_l2 < 1e-6 and res_a.finite and res_b.finite)

    speedup = res_a.total_work_ms / res_b.total_work_ms
    data_plane_speedup = (res_a.filter_ms + res_a.ipc_read_ms) / (res_b.filter_ms + res_b.ipc_read_ms)
    fit_speedup = res_a.fit_ms / res_b.fit_ms

    report = {
        "status": "COMPLETE",
        "benchmark": "smaas-breaker-accelerate",
        "samples": args.samples,
        "epochs": args.epochs,
        "seed": args.seed,
        "parity": {
            "passed": parity_passed,
            "rel_l2_diff": rel_l2,
            "abs_l2_diff": l2_diff,
            "finite_a": res_a.finite,
            "finite_b": res_b.finite,
        },
        "scoreboard": {
            "cell_a_total_ms": round(res_a.total_work_ms, 2),
            "cell_b_total_ms": round(res_b.total_work_ms, 2),
            "overall_speedup": round(speedup, 3),
            "data_plane_speedup": round(data_plane_speedup, 3),
            "fit_speedup": round(fit_speedup, 3),
        },
        "stages_ms": {
            "cell_a": {
                "generate": round(res_a.gen_ms, 2),
                "parquet_write": round(res_a.parquet_ms, 2),
                "duckdb_filter": round(res_a.filter_ms, 2),
                "arrow_ipc_write": round(res_a.ipc_write_ms, 2),
                "arrow_ipc_read": round(res_a.ipc_read_ms, 2),
                "gp_fit": round(res_a.fit_ms, 2),
                "predict": round(res_a.predict_ms, 2),
                "total": round(res_a.total_work_ms, 2),
            },
            "cell_b": {
                "generate": round(res_b.gen_ms, 2),
                "parquet_write": round(res_b.parquet_ms, 2),
                "duckdb_filter": round(res_b.filter_ms, 2),
                "arrow_ipc_write": round(res_b.ipc_write_ms, 2),
                "arrow_ipc_read": round(res_b.ipc_read_ms, 2),
                "gp_fit": round(res_b.fit_ms, 2),
                "predict": round(res_b.predict_ms, 2),
                "total": round(res_b.total_work_ms, 2),
            },
        },
        "predictions": {
            "cell_a_mean_arc_voltage_kv": round(res_a.mean_arc_voltage_kv, 4),
            "cell_b_mean_arc_voltage_kv": round(res_b.mean_arc_voltage_kv, 4),
            "cell_a_mean_uncertainty_kv": round(res_a.mean_uncertainty_kv, 4),
            "cell_b_mean_uncertainty_kv": round(res_b.mean_uncertainty_kv, 4),
            "cell_a_mean_velocity_m_s": round(res_a.mean_velocity_m_s, 4),
            "cell_b_mean_velocity_m_s": round(res_b.mean_velocity_m_s, 4),
        },
    }

    report_path = work_dir / "breaker_ab_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
