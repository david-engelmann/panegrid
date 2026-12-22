"""Canonical cross-repository Apache Arrow schemas matching CROSS_REPO_CONTRACTS.md."""

from __future__ import annotations

import pyarrow as pa

SCHEMA_CHRONICLE_TWIN_PATH_V1 = "chronicle.twin_path.v1"
SCHEMA_PROOFMARK_ROOFLINE_CERT_V1 = "proofmark.roofline_cert.v1"
SCHEMA_TRAMMEL_STEP_TRACE_V1 = "trammel.step_trace.v1"
SCHEMA_BACKSPLICE_CAUSAL_DAG_V1 = "backsplice.causal_dag.v1"
SCHEMA_GENERIC_TS_V1 = "generic.ts.v1"


def chronicle_twin_path_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("ts_event_ns", pa.timestamp("ns"), nullable=False),
            pa.field("arm_id", pa.uint8(), nullable=False),
            pa.field("mid_px_1e9", pa.int64(), nullable=False),
            pa.field("efficient_px_1e9", pa.int64(), nullable=False),
            pa.field(
                "bid_depth_l1_l10",
                pa.list_(pa.field("item", pa.int64(), nullable=False), 10),
                nullable=False,
            ),
            pa.field(
                "ask_depth_l1_l10",
                pa.list_(pa.field("item", pa.int64(), nullable=False), 10),
                nullable=False,
            ),
            pa.field("child_fill_qty", pa.int64(), nullable=False),
        ]
    )


def proofmark_roofline_cert_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("kernel_id", pa.utf8(), nullable=False),
            pa.field("variant", pa.utf8(), nullable=False),
            pa.field("batch_size", pa.uint32(), nullable=False),
            pa.field("arithmetic_intensity", pa.float32(), nullable=False),
            pa.field("achieved_tflops", pa.float32(), nullable=False),
            pa.field("hbm_gbps", pa.float32(), nullable=False),
            pa.field("tree_depth", pa.uint16(), nullable=False),
            pa.field("certified", pa.bool_(), nullable=False),
        ]
    )


def trammel_step_trace_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("step_idx", pa.uint32(), nullable=False),
            pa.field("token_id", pa.uint32(), nullable=False),
            pa.field("token_bytes", pa.binary(), nullable=False),
            pa.field("allowed_vocab_count", pa.uint32(), nullable=False),
            pa.field("pruned_prob_mass", pa.float32(), nullable=False),
            pa.field("jump_forward_bytes", pa.uint32(), nullable=False),
            pa.field("mask_latency_ns", pa.uint64(), nullable=False),
        ]
    )


def backsplice_causal_dag_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("node_id", pa.uint32(), nullable=False),
            pa.field(
                "parent_ids",
                pa.list_(pa.field("item", pa.uint32(), nullable=False)),
                nullable=False,
            ),
            pa.field("rr_event", pa.uint64(), nullable=False),
            pa.field("rr_ticks", pa.uint64(), nullable=False),
            pa.field("runtime_kind", pa.utf8(), nullable=False),
            pa.field("symbol", pa.utf8(), nullable=False),
            pa.field("file", pa.utf8(), nullable=False),
            pa.field("line", pa.uint32(), nullable=False),
            pa.field("addr", pa.uint64(), nullable=False),
            pa.field("value_before", pa.utf8(), nullable=False),
            pa.field("value_after", pa.utf8(), nullable=False),
            pa.field("is_divergence_root", pa.bool_(), nullable=False),
        ]
    )


def generic_ts_schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("ts_ns", pa.timestamp("ns"), nullable=False),
            pa.field("value_i64", pa.int64(), nullable=False),
            pa.field("category", pa.uint8(), nullable=False),
        ]
    )
