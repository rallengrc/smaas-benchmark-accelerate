---
title: "SMaaS Benchmark Accelerate: Circuit Breaker GP Surrogate"
description: "Runnable tabular gas-insulated circuit-breaker benchmark using DuckDB, Arrow IPC, and a BoTorch/GPyTorch multi-output Gaussian Process."
keywords:
  - smaas
  - circuit breaker
  - arc voltage
  - gaussian process
  - botorch
  - gpytorch
  - duckdb
  - pyarrow
category: reference
last_updated: "2026-11-27"
author: "AI assistant using Copilot SDK in VS Code"
related:
  - ../../Projects/task-profiler/PLAN2.md
  - ../../Projects/smaas-benchmark-accelerate/README.md
classification: 🟢🛡️ General
---

# 📌 SMaaS Benchmark Accelerate: Circuit Breaker GP Surrogate

> **Status:** Runnable synthetic benchmark with a real-data ingestion contract.  
> **Runtime target:** Kubernetes GPU spot node using `smaas-base:latest`; CPU smoke is an explicit alternative.

## 🎯 TL;DR

This benchmark generates tabular gas-insulated circuit-breaker operating cases,
writes them to zstd Parquet, filters them through embedded DuckDB, hands the
result off as Arrow IPC, and fits a multi-output Gaussian Process for arc
voltage and contact velocity. The posterior provides predictive intervals for
each output.

The bundled equations are smooth physics proxies. They are not a validated arc
or mechanical dynamic model and should be used for pipeline testing only.

## 🧱 Workload Contract

| Stage | Implementation | Input | Output |
|---|---|---|---|
| Generate | `data_pipeline.py` | Operating envelope + seed | Deterministic tabular cases |
| Persist/filter | `data_plane.py` | Pandas rows | Parquet → DuckDB → Arrow IPC |
| Fit | `surrogate.py` | Design parameters + measurements | Multi-output GP checkpoint |
| Predict | `surrogate.py` | New operating cases | Mean and 95% predictive interval |
| Submit | `k8s/rayjob-breaker.yaml` | GPU container | RayJob report and durable checkpoint |

Features are fill pressure, interrupting current, contact gap, gas temperature,
and arc duration. Targets are arc voltage and contact velocity.

## 🚀 Run Locally

```bash
.venv/bin/python3 -m pytest code/smaas-benchmark-accelerate/tests -v
.venv/bin/python3 code/smaas-benchmark-accelerate/run.py --smoke-test
```

Production-shaped local run:

```bash
.venv/bin/python3 code/smaas-benchmark-accelerate/run.py \
  --work-dir code/smaas-benchmark-accelerate/results \
  --samples 1024 --epochs 50 --device auto
```

## 📦 Container and Kubernetes

```bash
docker build \
  -t smaas-benchmark-accelerate:latest \
  code/smaas-benchmark-accelerate
```

The default image uses `smaas-base:latest` and runs the existing 1024-sample,
50-epoch CUDA workload. That base must be available to the builder.
To build and run a separate CPU synthetic smoke image:

```bash
docker build \
  --build-arg SMAAS_BASE_IMAGE=python:3.11-slim-bookworm@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39 \
  -t smaas-benchmark-accelerate:cpu \
  code/smaas-benchmark-accelerate

docker run --rm --cpus=1 --memory=2g \
  --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 \
  --mount type=bind,source=/absolute/path/to/writable-results,target=/results \
  smaas-benchmark-accelerate:cpu --work-dir /results --smoke-test --device cpu
```

The smoke writes Parquet, Arrow, `breaker-gp.pt`, and `run-report.json` under
`/results`. Bind-mounted results must be writable by container UID 10001.
The CPU alternative pins its base image, and PyTorch is pinned in the Dockerfile;
other dependencies remain constrained ranges, not a lockfile.
The default PyPI PyTorch distribution includes CUDA dependencies on Linux.
Use `--device cuda` with a compatible GPU-enabled container runtime, or build
with `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu` for a
smaller CPU-only PyTorch installation.

Replace `REGISTRY` and `TAG` in `k8s/rayjob-breaker.yaml`. The worker lands on
the `smaas-gpu-burst` Karpenter node pool and writes through the existing
`smaas-results-pvc`.

## 🧪 Data Path A — Seeded Synthetic Cases

This is the reproducible default. `generate_breaker_dataset()` draws five
operating variables from seeded NumPy ranges and derives arc voltage and contact
velocity. It does not fit a public equipment record to the samples.

```bash
.venv/bin/python3 code/smaas-benchmark-accelerate/run.py \
  --work-dir code/smaas-benchmark-accelerate/results/synthetic \
  --samples 128 --epochs 20 --seed 1234 --device cpu
```

The generated frame is written as zstd Parquet, filtered by DuckDB, handed off as
Arrow IPC, and then passed unchanged to the GP. For a measured CPU smoke path:

```bash
.venv/bin/python3 code/smaas-benchmark-accelerate/run.py \
  --smoke-test --device cpu
```

On 2026-11-27 this machine completed 128 synthetic samples and 20 optimizer
iterations in 2.98 seconds. Use only the command and report, not that timing, as
a portability guarantee.

## 🌐 Data Path B — Public SF6 Measurements

### Source and retrieval

- Repository: <https://github.com/HongXinyuan/SF6-Circuit-Breakers-Interruption-Data>
- Electrical source URL:
  <https://raw.githubusercontent.com/HongXinyuan/SF6-Circuit-Breakers-Interruption-Data/main/Raw_Data/Electrical_Raw_Data/Electrical_Raw_Data1.xlsx>
- Raw-data clarification:
  <https://raw.githubusercontent.com/HongXinyuan/SF6-Circuit-Breakers-Interruption-Data/main/Raw_Data/Clarification>
- Copyright file: <https://github.com/HongXinyuan/SF6-Circuit-Breakers-Interruption-Data/blob/main/LICENSE>
- Repository content observed on 2026-11-27: MIT code license, two electrical
  Excel files, one travel Excel file, material-property records and simulation
  UDF inputs. The README's example CC BY wording is placeholder text, so **do not
  redistribute the data until its data-specific license is confirmed**.

Keep public raw files outside Git and record their URL plus checksum:

```bash
mkdir -p code/smaas-benchmark-accelerate/data/upstream/sf6
curl -fL \
  "https://raw.githubusercontent.com/HongXinyuan/SF6-Circuit-Breakers-Interruption-Data/main/Raw_Data/Electrical_Raw_Data/Electrical_Raw_Data1.xlsx" \
  -o code/smaas-benchmark-accelerate/data/upstream/sf6/Electrical_Raw_Data1.xlsx
shasum -a 256 code/smaas-benchmark-accelerate/data/upstream/sf6/Electrical_Raw_Data1.xlsx
unzip -t code/smaas-benchmark-accelerate/data/upstream/sf6/Electrical_Raw_Data1.xlsx
```

### Tiny verification performed

The exact electrical file above was downloaded to temporary session storage,
not to this repository. The XLSX passed ZIP/XML parsing with the repository
`.venv`. Its first sheet is `Export`; rows 5-6 declare:

```text
Time [s] | UB [V] | Synthetic [kA] | Icoil [A]
```

The sheet contains 213,756 rows. The file is therefore readable, but it is
**not a drop-in replacement for the current five-feature/two-target GP**.
The 2026-11-27 synthetic smoke path also completed with finite prediction means
and intervals: 20 rows, 18 Arrow rows and one saved GP checkpoint.

### Required transformation

For each synchronized interruption event:

1. Read `Time`, `UB`, `Synthetic`, and `Icoil` without changing units.
2. Extract arc-duration and waveform statistics only within a documented event
   window.
3. Pair the electrical event to one row from `Travel_Raw_Data.xlsx`; derive
   velocity from `d(travel)/dt` using the recorded sample time.
4. Obtain fill pressure, gas temperature and contact gap from accompanying test
   metadata. Do not infer or fabricate missing values.
5. Emit the seven existing tabular fields plus `source_event_id`,
   `acquisition_hz`, `source_url`, `source_checksum`, filtering settings and
   unit metadata.
6. Split train/validation/test by physical test event, not by waveform window.
7. Run the synthetic test first, then the converted real frame through
   `write_parquet()`, `filter_to_arrow()` and `fit_surrogate()`.

Until pressure and temperature metadata are found and the travel/electrical
events are synchronized, mark the public path **source-verified, adapter
blocked**. A fallback is a separate one-input arc-voltage/time-series model, not
the current physics-proxy GP.

## 🔒 Correctness Gates

1. Parquet and Arrow conversions preserve filtered rows without pickling.
2. Predicted means and posterior intervals are finite.
3. Predictive intervals bracket the mean.
4. Validation groups are separated by physical configuration.
5. Model checkpoints retain scaling, training tensors, and architecture state.
6. Synthetic results validate compute and I/O only; physical claims require
   solver/experiment holdout data.
