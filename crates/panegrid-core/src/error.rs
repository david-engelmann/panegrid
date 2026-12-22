//! Error types for `panegrid-core`.

use thiserror::Error;

/// Result alias for `panegrid-core` operations.
pub type Result<T> = std::result::Result<T, PanegridError>;

/// Errors returned by Arrow ingestion, double-word rebasing, and oracle computation.
#[derive(Debug, Error)]
pub enum PanegridError {
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),

    #[error("empty Arrow stream: expected at least one row")]
    EmptyStream,

    #[error("unsupported or unrecognized schema: {0}")]
    UnsupportedSchema(String),

    #[error("schema validation failed for {schema}: {reason}")]
    SchemaMismatch { schema: String, reason: String },

    #[error("missing required column: {0}")]
    MissingColumn(String),

    #[error("invalid column type for {column}: expected {expected}, got {actual}")]
    ColumnTypeMismatch {
        column: String,
        expected: String,
        actual: String,
    },

    #[error("double-word rebase overflow: delta {value} - {origin} exceeds signed 64-bit range")]
    RebaseOverflow { value: i64, origin: i64 },

    #[error("invalid viewport bounds: width={width}, height={height}")]
    InvalidViewport { width: u32, height: u32 },

    #[error("invalid time range: min={min_ns}, max={max_ns}")]
    InvalidRange { min_ns: i64, max_ns: i64 },

    #[error("null value encountered in required non-null column {0} at row {1}")]
    UnexpectedNull(String, usize),
}
