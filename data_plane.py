from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_parquet(frame: pd.DataFrame, directory: Path | str) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "breaker-cases.parquet"
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="zstd")
    return path


def filter_to_arrow(parquet_path: Path | str, min_pressure_mpa: float):
    import duckdb

    pressure = float(min_pressure_mpa)
    with duckdb.connect(database=":memory:") as connection:
        relation = connection.execute(
            """
            SELECT run_id, fill_pressure_mpa, arc_voltage_kv, contact_velocity_m_s
            FROM read_parquet(?)
            WHERE fill_pressure_mpa >= ?
            ORDER BY run_id
            """,
            [Path(parquet_path).as_posix(), pressure],
        )
        return relation.to_arrow_table()


def arrow_to_file(table, path: Path | str) -> Path:
    import pyarrow as pa
    import pyarrow.ipc as ipc

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with pa.OSFile(destination.as_posix(), "wb") as sink, ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return destination


def file_to_arrow(path: Path | str, *, unlink: bool = False):
    import pyarrow as pa
    import pyarrow.ipc as ipc

    source = Path(path)
    with pa.memory_map(source.as_posix(), "r") as mapped:
        table = ipc.open_file(mapped).read_all()
    if unlink:
        source.unlink()
    return table
