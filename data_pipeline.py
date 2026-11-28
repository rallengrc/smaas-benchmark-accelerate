from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "fill_pressure_mpa",
    "interrupting_current_ka",
    "contact_gap_mm",
    "gas_temperature_k",
    "arc_duration_ms",
]
TARGET_COLUMNS = ["arc_voltage_kv", "contact_velocity_m_s"]


def generate_breaker_dataset(samples: int, seed: int = 1234) -> pd.DataFrame:
    if samples < 1:
        raise ValueError("samples must be positive")
    rng = np.random.default_rng(seed)
    fill_pressure = rng.uniform(0.35, 0.90, samples)
    interrupting_current = rng.uniform(20.0, 63.0, samples)
    contact_gap = rng.uniform(5.0, 42.0, samples)
    gas_temperature = rng.uniform(285.0, 335.0, samples)
    arc_duration = rng.uniform(7.0, 22.0, samples)

    pressure_factor = 0.82 + 0.34 * fill_pressure
    current_factor = interrupting_current / 40.0
    gap_factor = contact_gap / 25.0
    thermal_factor = gas_temperature / 300.0
    arc_voltage = (
        19.0
        + 1.8 * current_factor
        + 3.2 * gap_factor
        + 1.1 * arc_duration / 15.0
        - 4.0 * pressure_factor
        + 0.6 * thermal_factor
    )
    arc_voltage += rng.normal(0.0, 0.45, samples)

    contact_velocity = (
        2.0
        + 1.15 * fill_pressure
        + 0.025 * contact_gap
        - 0.012 * interrupting_current
        - 0.04 * (arc_duration - 14.0)
    )
    contact_velocity += rng.normal(0.0, 0.08, samples)
    contact_velocity = np.maximum(contact_velocity, 0.25)

    return pd.DataFrame(
        {
            "run_id": [f"breaker-{seed}-{index:06d}" for index in range(samples)],
            "fill_pressure_mpa": fill_pressure,
            "interrupting_current_ka": interrupting_current,
            "contact_gap_mm": contact_gap,
            "gas_temperature_k": gas_temperature,
            "arc_duration_ms": arc_duration,
            "arc_voltage_kv": arc_voltage,
            "contact_velocity_m_s": contact_velocity,
        }
    )
