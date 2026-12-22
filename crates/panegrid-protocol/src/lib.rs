//! Bounded-entropy (`<= 4 KiB`) algebraic human-agent viewport protocol (INV-05).

pub mod codec;
pub mod mcp;

pub use codec::{
    MAX_VIEWPORT_SUMMARY_BYTES, PGVP_MAGIC, PGVP_VERSION, ProtocolError, ViewportSummary,
    decode_pgvp_binary, encode_pgvp_binary, encode_pgvp_json,
};
pub use mcp::{McpEngineState, handle_mcp_request, mcp_tool_definitions};
