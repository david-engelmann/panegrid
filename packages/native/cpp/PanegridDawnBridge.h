#pragma once

#include "panegrid_ffi.h"

namespace panegrid::native {

/**
 * Attaches a Dawn `WGPUDevice` handle to `engine`.
 * When compiled with `-DPANEGRID_HAS_SKIA_GRAPHITE=1` alongside
 * `@shopify/react-native-skia` Graphite support, callers pass the shared
 * device imported via Skia Graphite's `importDevice` hook for zero-copy compositing.
 */
PanegridStatus bindDawnDeviceZeroCopy(
    PanegridEngine* engine,
    void* dawnDevicePtr,
    bool enableSkiaGraphite
);

}  // namespace panegrid::native
