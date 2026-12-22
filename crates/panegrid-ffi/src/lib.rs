//! C ABI bridge (`panegrid_ffi.h`) backing React Native Dawn (`@panegrid/native`),
//! optional Skia Graphite `importDevice` zero-copy device sharing, explicit
//! `context.present()` accounting, and iOS `AppState` background pause guards.

use std::ffi::c_void;
use std::ptr;
use std::slice;

use panegrid_core::{
    AppLifecycleState, DwU32, HistogramSummary, RebasedChunk, compute_baseline_histogram,
    compute_cross_filter, compute_m4_oracle, compute_viewport_metrics, ingest_arrow_ipc_stream,
};
use panegrid_protocol::{MAX_VIEWPORT_SUMMARY_BYTES, ViewportSummary, encode_pgvp_binary};

pub const PANEGRID_OK: u32 = 0;
pub const PANEGRID_ERR_NULL: u32 = 1;
pub const PANEGRID_ERR_INVALID_IPC: u32 = 2;
pub const PANEGRID_ERR_INVALID_STATE: u32 = 3;
pub const PANEGRID_ERR_PAUSED: u32 = 4;
pub const PANEGRID_ERR_BUFFER_TOO_SMALL: u32 = 5;
pub const PANEGRID_ERR_INTERNAL: u32 = 6;

pub const PANEGRID_LIFECYCLE_ACTIVE: u32 = 0;
pub const PANEGRID_LIFECYCLE_INACTIVE: u32 = 1;
pub const PANEGRID_LIFECYCLE_BACKGROUND: u32 = 2;

/// C-layout viewport & filter parameters mirroring `panegrid_ffi.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PanegridViewportParams {
    pub x_min_ns: i64,
    pub x_max_ns: i64,
    pub y_min_filter: i64,
    pub y_max_filter: i64,
    pub use_y_min: u32,
    pub use_y_max: u32,
    pub category_mask: u32,
    pub width_px: u32,
    pub height_px: u32,
    pub oled_dither_enabled: u32,
    pub use_rgba16float: u32,
}

/// Opaque engine handle owned across the C/C++ JSI boundary.
pub struct PanegridEngine {
    chunk: RebasedChunk,
    baseline: HistogramSummary,
    lifecycle: AppLifecycleState,
    dawn_device_ptr: usize,
    has_skia_graphite: bool,
    seq_id: u64,
    presented_frames: u64,
    width_px: u32,
    height_px: u32,
}

/// Creates a `PanegridEngine` strictly from an Apache Arrow IPC stream buffer.
///
/// # Safety
/// `ipc_ptr` must be valid for reads of `ipc_len` bytes, and `out_engine` must be
/// a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_create_from_ipc(
    ipc_ptr: *const u8,
    ipc_len: usize,
    width_px: u32,
    height_px: u32,
    out_engine: *mut *mut PanegridEngine,
) -> u32 {
    if ipc_ptr.is_null() || out_engine.is_null() || ipc_len == 0 {
        return PANEGRID_ERR_NULL;
    }
    let bytes = unsafe { slice::from_raw_parts(ipc_ptr, ipc_len) };
    let chunk = match ingest_arrow_ipc_stream(bytes) {
        Ok(c) => c,
        Err(_) => return PANEGRID_ERR_INVALID_IPC,
    };
    let baseline = compute_baseline_histogram(&chunk);
    let engine = Box::new(PanegridEngine {
        chunk,
        baseline,
        lifecycle: AppLifecycleState::Active,
        dawn_device_ptr: 0,
        has_skia_graphite: false,
        seq_id: 1,
        presented_frames: 0,
        width_px: width_px.max(1),
        height_px: height_px.max(1),
    });
    unsafe {
        *out_engine = Box::into_raw(engine);
    }
    PANEGRID_OK
}

/// Destroys a `PanegridEngine` created by `panegrid_engine_create_from_ipc`.
///
/// # Safety
/// `engine` must be null or a pointer returned by `panegrid_engine_create_from_ipc`
/// that has not yet been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_destroy(engine: *mut PanegridEngine) {
    if !engine.is_null() {
        unsafe {
            drop(Box::from_raw(engine));
        }
    }
}

/// Updates the host `AppState` lifecycle flag. Non-active states pause GPU step calls.
///
/// # Safety
/// `engine` must be a valid non-null `PanegridEngine` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_set_lifecycle(
    engine: *mut PanegridEngine,
    lifecycle_state: u32,
) -> u32 {
    if engine.is_null() {
        return PANEGRID_ERR_NULL;
    }
    let state = match lifecycle_state {
        PANEGRID_LIFECYCLE_ACTIVE => AppLifecycleState::Active,
        PANEGRID_LIFECYCLE_INACTIVE => AppLifecycleState::Inactive,
        PANEGRID_LIFECYCLE_BACKGROUND => AppLifecycleState::Background,
        _ => return PANEGRID_ERR_INVALID_STATE,
    };
    unsafe {
        (*engine).lifecycle = state;
    }
    PANEGRID_OK
}

/// Returns `1` if engine lifecycle is `Active`, `0` otherwise.
///
/// # Safety
/// `engine` must be null or a valid `PanegridEngine` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_is_active(engine: *const PanegridEngine) -> u32 {
    if engine.is_null() {
        return 0;
    }
    unsafe { u32::from((*engine).lifecycle == AppLifecycleState::Active) }
}

/// Stores a borrowed Dawn `WGPUDevice` pointer (optionally shared with Skia Graphite).
///
/// # Safety
/// `engine` must be a valid non-null `PanegridEngine` pointer. `dawn_device_ptr` is
/// treated strictly as an opaque borrowed handle and is never dereferenced by Rust.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_bind_dawn_device(
    engine: *mut PanegridEngine,
    dawn_device_ptr: *mut c_void,
    has_skia_graphite: u32,
) -> u32 {
    if engine.is_null() {
        return PANEGRID_ERR_NULL;
    }
    unsafe {
        (*engine).dawn_device_ptr = dawn_device_ptr as usize;
        (*engine).has_skia_graphite = has_skia_graphite != 0;
    }
    PANEGRID_OK
}

/// Reads the chunk row count and 64-bit double-word rebase origins.
///
/// # Safety
/// All non-null output pointers must be writable and properly aligned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_get_origins(
    engine: *const PanegridEngine,
    out_row_count: *mut u32,
    out_x_origin_i64: *mut i64,
    out_y_origin_i64: *mut i64,
) -> u32 {
    if engine.is_null() {
        return PANEGRID_ERR_NULL;
    }
    let eng = unsafe { &*engine };
    unsafe {
        if !out_row_count.is_null() {
            *out_row_count = eng.chunk.meta.row_count;
        }
        if !out_x_origin_i64.is_null() {
            *out_x_origin_i64 = eng.chunk.meta.x_origin_i64;
        }
        if !out_y_origin_i64.is_null() {
            *out_y_origin_i64 = eng.chunk.meta.y_origin_i64;
        }
    }
    PANEGRID_OK
}

/// Borrows the contiguous rebased `vec2<u32>` storage arrays for zero-copy Dawn upload.
///
/// # Safety
/// Returned pointers remain valid until `panegrid_engine_destroy` is called.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_borrow_dw_buffers(
    engine: *const PanegridEngine,
    out_x_dw_ptr: *mut *const u32,
    out_y_dw_ptr: *mut *const u32,
    out_cat_ptr: *mut *const u32,
    out_row_count: *mut usize,
) -> u32 {
    if engine.is_null() {
        return PANEGRID_ERR_NULL;
    }
    let eng = unsafe { &*engine };
    unsafe {
        if !out_x_dw_ptr.is_null() {
            *out_x_dw_ptr = eng.chunk.x_dw.as_ptr().cast::<u32>();
        }
        if !out_y_dw_ptr.is_null() {
            *out_y_dw_ptr = eng.chunk.y_dw.as_ptr().cast::<u32>();
        }
        if !out_cat_ptr.is_null() {
            *out_cat_ptr = eng.chunk.category.as_ptr();
        }
        if !out_row_count.is_null() {
            *out_row_count = eng.chunk.x_dw.len();
        }
    }
    PANEGRID_OK
}

/// Computes M4 decimation and encodes a bounded `<= 4096` byte `PGVP` binary summary.
/// Refuses to run when app lifecycle is `Inactive` or `Background`.
///
/// # Safety
/// `engine`, `params`, `out_pgvp_buf`, and `out_pgvp_len` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_step_and_summarize(
    engine: *mut PanegridEngine,
    params: *const PanegridViewportParams,
    out_pgvp_buf: *mut u8,
    out_pgvp_cap: usize,
    out_pgvp_len: *mut usize,
) -> u32 {
    if engine.is_null() || params.is_null() || out_pgvp_buf.is_null() || out_pgvp_len.is_null() {
        return PANEGRID_ERR_NULL;
    }
    let eng = unsafe { &mut *engine };
    if eng.lifecycle != AppLifecycleState::Active {
        return PANEGRID_ERR_PAUSED;
    }
    let p = unsafe { *params };
    let width = if p.width_px > 0 {
        p.width_px
    } else {
        eng.width_px
    };
    let height = if p.height_px > 0 {
        p.height_px
    } else {
        eng.height_px
    };
    let x_min_dw = DwU32::from_abs(
        p.x_min_ns
            .clamp(eng.chunk.meta.x_min_i64, eng.chunk.meta.x_max_i64),
        eng.chunk.meta.x_origin_i64,
    )
    .unwrap_or(DwU32::ZERO);
    let x_max_dw = DwU32::from_abs(
        p.x_max_ns
            .clamp(eng.chunk.meta.x_min_i64, eng.chunk.meta.x_max_i64),
        eng.chunk.meta.x_origin_i64,
    )
    .unwrap_or(DwU32::ZERO);
    let y_min = if p.use_y_min != 0 {
        DwU32::from_abs(
            p.y_min_filter
                .clamp(eng.chunk.meta.y_min_i64, eng.chunk.meta.y_max_i64),
            eng.chunk.meta.y_origin_i64,
        )
        .ok()
    } else {
        None
    };
    let y_max = if p.use_y_max != 0 {
        DwU32::from_abs(
            p.y_max_filter
                .clamp(eng.chunk.meta.y_min_i64, eng.chunk.meta.y_max_i64),
            eng.chunk.meta.y_origin_i64,
        )
        .ok()
    } else {
        None
    };

    let mask = compute_cross_filter(
        &eng.chunk,
        x_min_dw,
        x_max_dw,
        y_min,
        y_max,
        p.category_mask,
    );
    let m4 = compute_m4_oracle(&eng.chunk, &mask, x_min_dw, x_max_dw, width);
    let metrics = compute_viewport_metrics(
        &eng.chunk,
        &mask,
        &m4,
        &eng.baseline,
        x_min_dw,
        x_max_dw,
        y_min,
        y_max,
        p.category_mask,
        12,
    );
    let summary = ViewportSummary::from_metrics(
        eng.chunk.meta.schema,
        eng.seq_id,
        eng.chunk.meta.x_origin_i64,
        eng.chunk.meta.y_origin_i64,
        eng.chunk.meta.y_scale_i64,
        width,
        height,
        true,
        &metrics,
    );
    let bytes = match encode_pgvp_binary(&summary) {
        Ok(b) => b,
        Err(_) => return PANEGRID_ERR_INTERNAL,
    };
    if bytes.len() > out_pgvp_cap || bytes.len() > MAX_VIEWPORT_SUMMARY_BYTES {
        return PANEGRID_ERR_BUFFER_TOO_SMALL;
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), out_pgvp_buf, bytes.len());
        *out_pgvp_len = bytes.len();
    }
    eng.seq_id += 1;
    PANEGRID_OK
}

/// Records an explicit `context.present()` call from the React Native Dawn host.
///
/// # Safety
/// `engine` must be a valid non-null `PanegridEngine` pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn panegrid_engine_mark_presented(
    engine: *mut PanegridEngine,
    out_frame_count: *mut u64,
) -> u32 {
    if engine.is_null() {
        return PANEGRID_ERR_NULL;
    }
    let eng = unsafe { &mut *engine };
    eng.presented_frames += 1;
    if !out_frame_count.is_null() {
        unsafe {
            *out_frame_count = eng.presented_frames;
        }
    }
    PANEGRID_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use panegrid_core::{encode_arrow_ipc_stream, generate_chronicle_fixture};
    use panegrid_protocol::decode_pgvp_binary;

    #[test]
    fn ffi_lifecycle_zero_copy_borrow_and_summary() {
        let batch = generate_chronicle_fixture(256, 77, Some(100), 40_000_000_000).unwrap();
        let ipc = encode_arrow_ipc_stream(&[batch]).unwrap();

        let mut engine: *mut PanegridEngine = ptr::null_mut();
        let rc = unsafe {
            panegrid_engine_create_from_ipc(ipc.as_ptr(), ipc.len(), 128, 64, &mut engine)
        };
        assert_eq!(rc, PANEGRID_OK);
        assert!(!engine.is_null());

        let mut rows = 0u32;
        let mut x_orig = 0i64;
        let mut y_orig = 0i64;
        assert_eq!(
            unsafe { panegrid_engine_get_origins(engine, &mut rows, &mut x_orig, &mut y_orig) },
            PANEGRID_OK
        );
        assert_eq!(rows, 256);

        let mut x_ptr: *const u32 = ptr::null();
        let mut y_ptr: *const u32 = ptr::null();
        let mut c_ptr: *const u32 = ptr::null();
        let mut borrowed_rows = 0usize;
        assert_eq!(
            unsafe {
                panegrid_engine_borrow_dw_buffers(
                    engine,
                    &mut x_ptr,
                    &mut y_ptr,
                    &mut c_ptr,
                    &mut borrowed_rows,
                )
            },
            PANEGRID_OK
        );
        assert_eq!(borrowed_rows, 256);
        assert!(!x_ptr.is_null() && !y_ptr.is_null() && !c_ptr.is_null());

        let params = PanegridViewportParams {
            x_min_ns: i64::MIN / 2,
            x_max_ns: i64::MAX / 2,
            y_min_filter: 0,
            y_max_filter: 0,
            use_y_min: 0,
            use_y_max: 0,
            category_mask: u32::MAX,
            width_px: 128,
            height_px: 64,
            oled_dither_enabled: 1,
            use_rgba16float: 1,
        };
        let mut buf = [0u8; MAX_VIEWPORT_SUMMARY_BYTES];
        let mut out_len = 0usize;
        assert_eq!(
            unsafe {
                panegrid_engine_step_and_summarize(
                    engine,
                    &params,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut out_len,
                )
            },
            PANEGRID_OK
        );
        assert!(out_len > 0 && out_len <= MAX_VIEWPORT_SUMMARY_BYTES);
        let decoded = decode_pgvp_binary(&buf[..out_len]).unwrap();
        assert_eq!(decoded.total_rows, 256);

        // Background lifecycle pauses step/summarize to protect iOS Metal queue.
        assert_eq!(
            unsafe { panegrid_engine_set_lifecycle(engine, PANEGRID_LIFECYCLE_BACKGROUND) },
            PANEGRID_OK
        );
        assert_eq!(unsafe { panegrid_engine_is_active(engine) }, 0);
        assert_eq!(
            unsafe {
                panegrid_engine_step_and_summarize(
                    engine,
                    &params,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &mut out_len,
                )
            },
            PANEGRID_ERR_PAUSED
        );

        let mut frames = 0u64;
        assert_eq!(
            unsafe { panegrid_engine_mark_presented(engine, &mut frames) },
            PANEGRID_OK
        );
        assert_eq!(frames, 1);

        unsafe { panegrid_engine_destroy(engine) };
    }
}
