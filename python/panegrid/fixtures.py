"""PyArrow fixture helpers exercising true zero-copy __arrow_c_stream__ PyCapsule ingress."""

from __future__ import annotations

import pyarrow as pa

from panegrid._native import generate_fixture_ipc
from panegrid.schemas import (
    SCHEMA_BACKSPLICE_CAUSAL_DAG_V1,
    SCHEMA_CHRONICLE_TWIN_PATH_V1,
    SCHEMA_PROOFMARK_ROOFLINE_CERT_V1,
    SCHEMA_TRAMMEL_STEP_TRACE_V1,
)


def load_fixture_table(schema_tag: str = SCHEMA_CHRONICLE_TWIN_PATH_V1, num_rows: int = 1024, seed: int = 42) -> pa.Table:
    ipc = generate_fixture_ipc(schema_tag, num_rows, seed)
    reader = pa.ipc.open_stream(ipc)
    return reader.read_all()


__all__ = [
    "SCHEMA_BACKSPLICE_CAUSAL_DAG_V1",
    "SCHEMA_CHRONICLE_TWIN_PATH_V1",
    "SCHEMA_PROOFMARK_ROOFLINE_CERT_V1",
    "SCHEMA_TRAMMEL_STEP_TRACE_V1",
    "load_fixture_table",
]
