#include "PanegridDawnBridge.h"

#if defined(PANEGRID_HAS_SKIA_GRAPHITE) && PANEGRID_HAS_SKIA_GRAPHITE
// When @shopify/react-native-skia Graphite headers are present, Skia shares the
// exact Dawn WGPUDevice via `importDevice` so panegrid renders zero-copy into
// Graphite surfaces without staging readbacks.
#endif

namespace panegrid::native {

PanegridStatus bindDawnDeviceZeroCopy(
    PanegridEngine* engine,
    void* dawnDevicePtr,
    bool enableSkiaGraphite
) {
  if (engine == nullptr) {
    return PANEGRID_ERR_NULL;
  }
#if defined(PANEGRID_HAS_SKIA_GRAPHITE) && PANEGRID_HAS_SKIA_GRAPHITE
  const uint32_t graphiteFlag = enableSkiaGraphite ? 1u : 0u;
#else
  (void)enableSkiaGraphite;
  const uint32_t graphiteFlag = 0u;
#endif
  return panegrid_engine_bind_dawn_device(engine, dawnDevicePtr, graphiteFlag);
}

}  // namespace panegrid::native
