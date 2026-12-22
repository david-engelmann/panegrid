"""panegrid: Apache Arrow + portable WGSL visual query engine and <= 4 KiB agent viewport protocol."""

from panegrid._native import Engine, generate_fixture_ipc, max_summary_bytes
from panegrid.schemas import (
    SCHEMA_BACKSPLICE_CAUSAL_DAG_V1,
    SCHEMA_CHRONICLE_TWIN_PATH_V1,
    SCHEMA_GENERIC_TS_V1,
    SCHEMA_PROOFMARK_ROOFLINE_CERT_V1,
    SCHEMA_TRAMMEL_STEP_TRACE_V1,
    backsplice_causal_dag_schema,
    chronicle_twin_path_schema,
    generic_ts_schema,
    proofmark_roofline_cert_schema,
    trammel_step_trace_schema,
)

__version__ = "0.1.0"

__all__ = [
    "Engine",
    "SCHEMA_BACKSPLICE_CAUSAL_DAG_V1",
    "SCHEMA_CHRONICLE_TWIN_PATH_V1",
    "SCHEMA_GENERIC_TS_V1",
    "SCHEMA_PROOFMARK_ROOFLINE_CERT_V1",
    "SCHEMA_TRAMMEL_STEP_TRACE_V1",
    "__version__",
    "backsplice_causal_dag_schema",
    "chronicle_twin_path_schema",
    "generate_fixture_ipc",
    "generic_ts_schema",
    "max_summary_bytes",
    "proofmark_roofline_cert_schema",
    "trammel_step_trace_schema",
]
