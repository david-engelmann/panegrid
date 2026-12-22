# `@panegrid/native`

React Native `>= 0.81.0` Dawn adapter built strictly on `react-native-webgpu >= 0.5.17` (never deprecated `react-native-wgpu`). Includes:

- Thin C++ JSI `HostObject` (`cpp/PanegridHostObject.{h,cpp}`) wrapping Rust `panegrid-ffi` (`panegrid_ffi.h`) for zero-JSON Arrow IPC ingestion.
- Optional `#if PANEGRID_HAS_SKIA_GRAPHITE` zero-copy device-sharing bridge (`cpp/PanegridDawnBridge.{h,cpp}`) for `@shopify/react-native-skia` Graphite `importDevice`.
- `DawnFrameScheduler` enforcing explicit `context.present()` after `device.queue.submit(...)` and immediate GPU submission pause when `AppState !== "active"`.
- `MappedBufferGuard` tracking mapped state explicitly (never checking `ArrayBuffer.byteLength === 0` after `unmap()`).
- Default `rgba16float` surface target paired with 1-LSB triangular PDF blue-noise dithering against OLED gradient banding.

Licensed under `Apache-2.0`.
