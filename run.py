#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data_pipeline import generate_breaker_dataset
from data_plane import arrow_to_file, filter_to_arrow, write_parquet
from surrogate import GPConfig, fit_surrogate, predict_surrogate, save_surrogate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the tabular circuit-breaker GP benchmark.")
    parser.add_argument("--work-dir", type=Path, default=Path("results"))
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.samples = min(args.samples, 20)
        args.epochs = 5
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    frame = generate_breaker_dataset(args.samples, args.seed)
    parquet = write_parquet(frame, work_dir / "parquet")
    arrow = filter_to_arrow(parquet, min_pressure_mpa=0.45)
    arrow_file = arrow_to_file(arrow, work_dir / "breaker-filtered.arrow")

    fitted = fit_surrogate(frame, GPConfig(epochs=args.epochs, device=args.device, seed=args.seed))
    prediction = predict_surrogate(fitted, frame.iloc[: min(8, len(frame))])
    checkpoint = save_surrogate(fitted, work_dir / "breaker-gp.pt")
    report = {
        "status": "ok",
        "benchmark": "smaas-benchmark-accelerate",
        "samples": int(len(frame)),
        "device": fitted.device,
        "data_plane": {
            "parquet_path": parquet.as_posix(),
            "arrow_path": arrow_file.as_posix(),
            "arrow_rows": int(arrow.num_rows),
        },
        "prediction": {
            "mean_abs_arc_voltage_kv": float(np.abs(prediction.mean[:, 0]).mean()),
            "mean_uncertainty_kv": float((prediction.upper[:, 0] - prediction.lower[:, 0]).mean()),
            "finite": bool(np.isfinite(prediction.mean).all() and np.isfinite(prediction.variance).all()),
        },
        "checkpoint": checkpoint.as_posix(),
    }
    report_path = work_dir / "run-report.json"
    report["report_path"] = report_path.as_posix()
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", errors="replace")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
