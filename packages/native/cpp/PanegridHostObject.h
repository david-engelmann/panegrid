#pragma once

#include <cstdint>
#include <jsi/jsi.h>

#include "panegrid_ffi.h"

namespace panegrid::native {

/**
 * Thin C++ JSI HostObject wrapping the Rust `panegrid-ffi` staticlib so Apache Arrow
 * IPC ArrayBuffers transfer directly into Dawn `WGPUDevice` memory without JSON.
 *
 * Lifecycle contract:
 * - Always call `setLifecycleState()` from RN `AppState` so iOS background GPU submissions pause.
 * - Always call `markPresented()` directly after `context.present()` on the RN Dawn context.
 */
class PanegridHostObject final : public facebook::jsi::HostObject {
public:
  PanegridHostObject(PanegridEngine* engine);
  ~PanegridHostObject() override;

  PanegridHostObject(const PanegridHostObject&) = delete;
  PanegridHostObject& operator=(const PanegridHostObject&) = delete;

  facebook::jsi::Value get(facebook::jsi::Runtime& rt, const facebook::jsi::PropNameID& name) override;
  std::vector<facebook::jsi::PropNameID> getPropertyNames(facebook::jsi::Runtime& rt) override;

  static void install(facebook::jsi::Runtime& rt);

private:
  PanegridEngine* engine_{nullptr};
};

}  // namespace panegrid::native
