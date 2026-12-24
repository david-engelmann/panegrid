from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pytest

import panegrid
from panegrid import (
    Engine,
    SCHEMA_BACKSPLICE_CAUSAL_DAG_V1,
    SCHEMA_CHRONICLE_TWIN_PATH_V1,
    SCHEMA_PROOFMARK_ROOFLINE_CERT_V1,
    SCHEMA_TRAMMEL_STEP_TRACE_V1,
    generate_fixture_ipc,
    max_summary_bytes,
)
from panegrid.fixtures import load_fixture_table


@pytest.mark.parametrize(
    "schema_tag",
    [
        SCHEMA_CHRONICLE_TWIN_PATH_V1,
        SCHEMA_PROOFMARK_ROOFLINE_CERT_V1,
        SCHEMA_TRAMMEL_STEP_TRACE_V1,
        SCHEMA_BACKSPLICE_CAUSAL_DAG_V1,
    ],
)
def test_pycapsule_zero_copy_ingest_all_cross_repo_schemas(schema_tag: str) -> None:
    table = load_fixture_table(schema_tag, num_rows=256, seed=7)
    assert hasattr(table, "__arrow_c_stream__")
    engine = Engine.from_arrow(table, width_px=320, height_px=180)
    assert engine.schema_name == schema_tag
    assert engine.row_count == 256

    summary_json = engine.summary_json(max_outliers=16)
    summary_bin = engine.summary_pgvp(max_outliers=16)
    assert len(summary_json.encode("utf-8")) <= max_summary_bytes() == 4096
    assert len(summary_bin) <= 4096
    assert summary_bin[:4] == b"PGVP"

    parsed = json.loads(summary_json)
    assert parsed["schema"] == schema_tag
    assert parsed["visible_rows"] == 256
    assert parsed["quantiles_exact"] is True


def test_single_nanosecond_precision_and_flash_spike_witness() -> None:
    origin_ns = 1_797_945_600_000_000_000
    base = origin_ns + 86_400_000_000_000
    ts = pa.array([base, base + 1, base + 2, base + 3], type=pa.timestamp("ns"))
    vals = pa.array([100, 100, 999_999_999, 101], type=pa.int64())
    cats = pa.array([0, 1, 2, 3], type=pa.uint8())
    table = pa.table({"ts_ns": ts, "value_i64": vals, "category": cats})

    engine = Engine.from_arrow(table, width_px=4, height_px=4)
    assert engine.x_origin_i64 == base
    summary = json.loads(engine.summary_json(x_min_ns=base, x_max_ns=base + 3))
    assert summary["visible_rows"] == 4
    assert summary["q"]["max_i64"] == 999_999_999
    assert any(w["row_idx"] == 2 and w["value_i64"] == 999_999_999 for w in summary["outliers"])


def test_mcp_roundtrip_and_headless_png(tmp_path: Path) -> None:
    ipc = generate_fixture_ipc(SCHEMA_CHRONICLE_TWIN_PATH_V1, num_rows=512, seed=99)
    engine = Engine.from_arrow_ipc(ipc, width_px=320, height_px=180)

    init = json.loads(engine.handle_mcp(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"})) or "{}")
    assert init["result"]["serverInfo"]["name"] == "panegrid-mcp"

    assert engine.handle_mcp(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})) is None

    call = json.loads(
        engine.handle_mcp(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "get_viewport_summary", "arguments": {"max_outliers": 12}},
                }
            )
        )
        or "{}"
    )
    text = call["result"]["content"][0]["text"]
    assert len(text.encode("utf-8")) <= 4096

    out_png = tmp_path / "panegrid_test.png"
    wall_ms, _gpu_ms = engine.render_png(str(out_png), width_px=320, height_px=180)
    assert wall_ms >= 0.0
    assert out_png.exists() and out_png.stat().st_size > 100
    assert panegrid.__version__ == "0.2.0"
