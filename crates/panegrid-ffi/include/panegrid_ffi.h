#ifndef PANEGRID_FFI_H
#define PANEGRID_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PANEGRID_MAX_SUMMARY_BYTES 4096

typedef enum PanegridStatus {
    PANEGRID_OK = 0,
    PANEGRID_ERR_NULL = 1,
    PANEGRID_ERR_INVALID_IPC = 2,
    PANEGRID_ERR_INVALID_STATE = 3,
    PANEGRID_ERR_PAUSED = 4,
    PANEGRID_ERR_BUFFER_TOO_SMALL = 5,
    PANEGRID_ERR_INTERNAL = 6
} PanegridStatus;

typedef enum PanegridLifecycle {
    PANEGRID_LIFECYCLE_ACTIVE = 0,
    PANEGRID_LIFECYCLE_INACTIVE = 1,
    PANEGRID_LIFECYCLE_BACKGROUND = 2
} PanegridLifecycle;

typedef struct PanegridEngine PanegridEngine;

typedef struct PanegridViewportParams {
    int64_t x_min_ns;
    int64_t x_max_ns;
    int64_t y_min_filter;
    int64_t y_max_filter;
    uint32_t use_y_min;
    uint32_t use_y_max;
    uint32_t category_mask;
    uint32_t width_px;
    uint32_t height_px;
    uint32_t oled_dither_enabled;
    uint32_t use_rgba16float;
} PanegridViewportParams;

/* Create an engine handle from an Arrow IPC stream (zero-JSON data plane, INV-01). */
PanegridStatus panegrid_engine_create_from_ipc(
    const uint8_t* ipc_ptr,
    size_t ipc_len,
    uint32_t width_px,
    uint32_t height_px,
    PanegridEngine** out_engine
);

/* Destroy an engine handle previously created by panegrid_engine_create_from_ipc. */
void panegrid_engine_destroy(PanegridEngine* engine);

/* Update host AppState lifecycle (pauses GPU submissions when not Active). */
PanegridStatus panegrid_engine_set_lifecycle(
    PanegridEngine* engine,
    uint32_t lifecycle_state
);

/* Query whether GPU submissions are currently permitted. */
uint32_t panegrid_engine_is_active(const PanegridEngine* engine);

/* Attach an external Dawn / Skia Graphite native WGPUDevice handle (opaque borrowed pointer). */
PanegridStatus panegrid_engine_bind_dawn_device(
    PanegridEngine* engine,
    void* dawn_device_ptr,
    uint32_t has_skia_graphite
);

/* Return row count and chunk origins for double-word shader uniforms. */
PanegridStatus panegrid_engine_get_origins(
    const PanegridEngine* engine,
    uint32_t* out_row_count,
    int64_t* out_x_origin_i64,
    int64_t* out_y_origin_i64
);

/* Compute the M4 pixel-column decimation and write PGVP <= 4 KiB binary summary.
 * Returns PANEGRID_ERR_PAUSED if lifecycle != Active so iOS background submissions never fire.
 */
PanegridStatus panegrid_engine_step_and_summarize(
    PanegridEngine* engine,
    const PanegridViewportParams* params,
    uint8_t* out_pgvp_buf,
    size_t out_pgvp_cap,
    size_t* out_pgvp_len
);

/* Zero-copy export of rebased double-word X/Y coordinates (vec2<u32> packed hi,lo)
 * directly for Dawn writeBuffer / mapped upload without JSON conversion.
 */
PanegridStatus panegrid_engine_borrow_dw_buffers(
    const PanegridEngine* engine,
    const uint32_t** out_x_dw_ptr,
    const uint32_t** out_y_dw_ptr,
    const uint32_t** out_cat_ptr,
    size_t* out_row_count
);

/* Explicit frame-present accounting hook paired with context.present() in Dawn. */
PanegridStatus panegrid_engine_mark_presented(
    PanegridEngine* engine,
    uint64_t* out_frame_count
);

#ifdef __cplusplus
}
#endif

#endif /* PANEGRID_FFI_H */
