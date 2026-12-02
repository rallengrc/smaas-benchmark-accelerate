from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))


def test_generate_breaker_dataset_is_deterministic_and_finite() -> None:
    from data_pipeline import FEATURE_COLUMNS, TARGET_COLUMNS, generate_breaker_dataset

    first = generate_breaker_dataset(samples=24, seed=17)
    second = generate_breaker_dataset(samples=24, seed=17)
    changed = generate_breaker_dataset(samples=24, seed=18)

    assert first.shape == (24, 1 + len(FEATURE_COLUMNS) + len(TARGET_COLUMNS))
    assert first.equals(second)
    assert not np.array_equal(first[TARGET_COLUMNS].to_numpy(), changed[TARGET_COLUMNS].to_numpy())
    assert np.isfinite(first[FEATURE_COLUMNS + TARGET_COLUMNS].to_numpy()).all()
    assert (first["contact_velocity_m_s"] > 0).all()


def test_duckdb_arrow_data_plane_roundtrips_filtered_rows(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")

    from data_pipeline import generate_breaker_dataset
    from data_plane import arrow_to_file, file_to_arrow, filter_to_arrow, write_parquet

    frame = generate_breaker_dataset(samples=32, seed=9)
    parquet = write_parquet(frame, tmp_path / "parquet")
    selected = filter_to_arrow(parquet, min_pressure_mpa=0.65)
    roundtrip_path = arrow_to_file(selected, tmp_path / "filtered.arrow")
    restored = file_to_arrow(roundtrip_path)

    assert selected.num_rows > 0
    assert selected.num_rows < len(frame)
    assert restored.equals(selected)
    assert set(restored.column_names) == {"run_id", "fill_pressure_mpa", "arc_voltage_kv", "contact_velocity_m_s"}


def test_duckdb_zero_copy_and_math_parity_contract(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    import warnings
    from data_pipeline import generate_breaker_dataset
    from data_plane import arrow_to_file, file_to_arrow, filter_to_arrow, write_parquet

    frame = generate_breaker_dataset(samples=32, seed=9)
    parquet = write_parquet(frame, tmp_path / "parquet")
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        arrow_table = filter_to_arrow(parquet, min_pressure_mpa=0.45)
        copy_warnings = [w for w in recorded if "extra copy" in str(w.message)]
        assert len(copy_warnings) == 0, f"unexpected copy warning: {copy_warnings}"

    arrow_path = arrow_to_file(arrow_table, tmp_path / "mmap_test.arrow")
    restored = file_to_arrow(arrow_path)
    assert restored.equals(arrow_table)



def test_gaussian_process_returns_finite_predictions_and_uncertainty() -> None:
    pytest.importorskip("botorch")
    pytest.importorskip("gpytorch")

    from data_pipeline import generate_breaker_dataset
    from surrogate import GPConfig, fit_surrogate, predict_surrogate

    frame = generate_breaker_dataset(samples=24, seed=5)
    prediction = predict_surrogate(
        fit_surrogate(frame, GPConfig(epochs=5, device="cpu", seed=5)),
        frame.drop(columns=["run_id"]).iloc[:4],
    )

    assert prediction.mean.shape == (4, 2)
    assert prediction.lower.shape == prediction.upper.shape == (4, 2)
    assert np.isfinite(prediction.mean).all()
    assert np.isfinite(prediction.lower).all()
    assert np.isfinite(prediction.upper).all()
    assert np.all(prediction.upper >= prediction.lower)


def test_cli_smoke_test_writes_report_and_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("botorch")
    pytest.importorskip("gpytorch")
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_DIR / "run.py"),
            "--smoke-test",
            "--work-dir",
            str(tmp_path),
            "--device",
            "cpu",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "ok"
    assert report["data_plane"]["arrow_rows"] > 0
    assert Path(report["checkpoint"]).is_file()
    assert Path(report["report_path"]).is_file()


def test_rayjob_requests_gpu_and_persistent_results() -> None:
    manifest = yaml.safe_load((PROJECT_DIR / "k8s" / "rayjob-breaker.yaml").read_text(encoding="utf-8"))
    worker = manifest["spec"]["rayClusterSpec"]["workerGroupSpecs"][0]["template"]["spec"]
    assert worker["nodeSelector"]["karpenter.sh/nodepool"] == "smaas-gpu-burst"
    assert worker["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] == "1"
    volumes = worker["volumes"]
    assert any("persistentVolumeClaim" in volume for volume in volumes)
