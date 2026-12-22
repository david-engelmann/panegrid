#include "PanegridHostObject.h"
#include "PanegridDawnBridge.h"

#include <cstring>
#include <stdexcept>
#include <vector>

namespace panegrid::native {

namespace jsi = facebook::jsi;

PanegridHostObject::PanegridHostObject(PanegridEngine* engine) : engine_(engine) {}

PanegridHostObject::~PanegridHostObject() {
  if (engine_ != nullptr) {
    panegrid_engine_destroy(engine_);
    engine_ = nullptr;
  }
}

std::vector<jsi::PropNameID> PanegridHostObject::getPropertyNames(jsi::Runtime& rt) {
  std::vector<jsi::PropNameID> props;
  props.push_back(jsi::PropNameID::forAscii(rt, "setLifecycleState"));
  props.push_back(jsi::PropNameID::forAscii(rt, "isActive"));
  props.push_back(jsi::PropNameID::forAscii(rt, "bindDawnDevice"));
  props.push_back(jsi::PropNameID::forAscii(rt, "stepAndSummarize"));
  props.push_back(jsi::PropNameID::forAscii(rt, "markPresented"));
  props.push_back(jsi::PropNameID::forAscii(rt, "getOrigins"));
  return props;
}

jsi::Value PanegridHostObject::get(jsi::Runtime& rt, const jsi::PropNameID& name) {
  const std::string key = name.utf8(rt);

  if (key == "setLifecycleState") {
    return jsi::Function::createFromHostFunction(
        rt, name, 1,
        [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
          if (count < 1 || !args[0].isNumber()) {
            throw jsi::JSError(runtime, "setLifecycleState expects numeric lifecycle code");
          }
          const auto code = static_cast<uint32_t>(args[0].asNumber());
          const auto rc = panegrid_engine_set_lifecycle(engine_, code);
          return jsi::Value(rc == PANEGRID_OK);
        });
  }

  if (key == "isActive") {
    return jsi::Function::createFromHostFunction(
        rt, name, 0,
        [this](jsi::Runtime&, const jsi::Value&, const jsi::Value*, size_t) {
          return jsi::Value(panegrid_engine_is_active(engine_) != 0);
        });
  }

  if (key == "bindDawnDevice") {
    return jsi::Function::createFromHostFunction(
        rt, name, 2,
        [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
          if (count < 1 || !args[0].isNumber()) {
            throw jsi::JSError(runtime, "bindDawnDevice expects native device handle integer");
          }
          const auto ptrVal = static_cast<uintptr_t>(args[0].asNumber());
          const bool hasSkia = count >= 2 && args[1].isBool() && args[1].getBool();
          const auto rc = bindDawnDeviceZeroCopy(engine_, reinterpret_cast<void*>(ptrVal), hasSkia);
          return jsi::Value(rc == PANEGRID_OK);
        });
  }

  if (key == "getOrigins") {
    return jsi::Function::createFromHostFunction(
        rt, name, 0,
        [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value*, size_t) {
          uint32_t rows = 0;
          int64_t xOrig = 0;
          int64_t yOrig = 0;
          panegrid_engine_get_origins(engine_, &rows, &xOrig, &yOrig);
          jsi::Object obj(runtime);
          obj.setProperty(runtime, "rows", static_cast<double>(rows));
          obj.setProperty(runtime, "xOrigin", jsi::String::createFromUtf8(runtime, std::to_string(xOrig)));
          obj.setProperty(runtime, "yOrigin", jsi::String::createFromUtf8(runtime, std::to_string(yOrig)));
          return jsi::Value(std::move(obj));
        });
  }

  if (key == "stepAndSummarize") {
    return jsi::Function::createFromHostFunction(
        rt, name, 1,
        [this](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
          if (count < 1 || !args[0].isObject()) {
            throw jsi::JSError(runtime, "stepAndSummarize expects viewport params object");
          }
          auto o = args[0].asObject(runtime);
          PanegridViewportParams params{};
          params.x_min_ns = static_cast<int64_t>(o.getProperty(runtime, "xMinNs").asNumber());
          params.x_max_ns = static_cast<int64_t>(o.getProperty(runtime, "xMaxNs").asNumber());
          params.category_mask = static_cast<uint32_t>(o.getProperty(runtime, "categoryMask").asNumber());
          params.width_px = static_cast<uint32_t>(o.getProperty(runtime, "widthPx").asNumber());
          params.height_px = static_cast<uint32_t>(o.getProperty(runtime, "heightPx").asNumber());
          params.oled_dither_enabled = o.getProperty(runtime, "oledDither").getBool() ? 1u : 0u;
          params.use_rgba16float = o.getProperty(runtime, "rgba16Float").getBool() ? 1u : 0u;

          uint8_t stackBuf[PANEGRID_MAX_SUMMARY_BYTES];
          size_t outLen = 0;
          const auto rc = panegrid_engine_step_and_summarize(
              engine_, &params, stackBuf, sizeof(stackBuf), &outLen);
          if (rc == PANEGRID_ERR_PAUSED) {
            return jsi::Value::null();
          }
          if (rc != PANEGRID_OK) {
            throw jsi::JSError(runtime, "panegrid_engine_step_and_summarize failed");
          }
          jsi::Function arrayBufferCtor =
              runtime.global().getPropertyAsFunction(runtime, "ArrayBuffer");
          auto ab = arrayBufferCtor.callAsConstructor(runtime, static_cast<double>(outLen))
                        .asObject(runtime)
                        .getArrayBuffer(runtime);
          std::memcpy(ab.data(runtime), stackBuf, outLen);
          return jsi::Value(std::move(ab));
        });
  }

  if (key == "markPresented") {
    return jsi::Function::createFromHostFunction(
        rt, name, 0,
        [this](jsi::Runtime&, const jsi::Value&, const jsi::Value*, size_t) {
          uint64_t frames = 0;
          panegrid_engine_mark_presented(engine_, &frames);
          return jsi::Value(static_cast<double>(frames));
        });
  }

  return jsi::Value::undefined();
}

void PanegridHostObject::install(jsi::Runtime& rt) {
  auto ctor = jsi::Function::createFromHostFunction(
      rt,
      jsi::PropNameID::forAscii(rt, "__panegridCreateEngineFromArrowIPC"),
      3,
      [](jsi::Runtime& runtime, const jsi::Value&, const jsi::Value* args, size_t count) {
        if (count < 3 || !args[0].isObject()) {
          throw jsi::JSError(runtime, "expected (ArrayBuffer, widthPx, heightPx)");
        }
        auto ab = args[0].asObject(runtime).getArrayBuffer(runtime);
        const uint32_t width = static_cast<uint32_t>(args[1].asNumber());
        const uint32_t height = static_cast<uint32_t>(args[2].asNumber());
        PanegridEngine* engine = nullptr;
        const auto rc = panegrid_engine_create_from_ipc(
            ab.data(runtime), ab.size(runtime), width, height, &engine);
        if (rc != PANEGRID_OK || engine == nullptr) {
          throw jsi::JSError(runtime, "failed to ingest Arrow IPC stream in panegrid-ffi");
        }
        return jsi::Object::createFromHostObject(
            runtime, std::make_shared<PanegridHostObject>(engine));
      });
  rt.global().setProperty(rt, "__panegridCreateEngineFromArrowIPC", std::move(ctor));
}

}  // namespace panegrid::native
