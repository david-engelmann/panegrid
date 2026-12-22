//! Decoupled `PresentationSurface` abstraction shared across headless CI,
//! Browser WebGPU (`@panegrid/react`), and React Native Dawn (`@panegrid/native`).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Host lifecycle state mirroring iOS/Android `AppState` and browser visibility.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum AppLifecycleState {
    #[default]
    Active,
    Inactive,
    Background,
}

/// Supported presentation pixel formats.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum PixelFormat {
    #[default]
    Rgba8UnormSrgb,
    Bgra8UnormSrgb,
    /// HDR/wide-gamut target paired with 1-LSB triangular blue-noise dithering against OLED banding.
    Rgba16Float,
}

/// Configuration for any `PresentationSurface` implementation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceConfig {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    /// Enables 1-LSB triangular blue-noise dithering in fragment shaders.
    pub oled_dither_enabled: bool,
    /// Requires explicit `context.present()` after queue submit (required for RN Dawn).
    pub explicit_present: bool,
}

impl Default for SurfaceConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            format: PixelFormat::Rgba8UnormSrgb,
            oled_dither_enabled: true,
            explicit_present: true,
        }
    }
}

/// Static capability descriptor exposed by a concrete `PresentationSurface`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfaceCapabilities {
    pub backend_name: String,
    pub supports_rgba16float: bool,
    pub supports_zero_copy_arrow: bool,
    pub supports_skia_graphite_import: bool,
    pub supports_readback: bool,
    pub requires_explicit_present: bool,
}

/// Handle representing one acquired presentation frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SurfaceFrame {
    pub frame_id: u64,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
}

/// Errors produced by `PresentationSurface` operations.
#[derive(Debug, Error)]
pub enum SurfaceError {
    #[error("surface is paused due to app lifecycle state {0:?}")]
    Paused(AppLifecycleState),

    #[error("invalid surface dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },

    #[error("surface backend failure: {0}")]
    Backend(String),

    #[error("surface readback is not supported by this backend")]
    ReadbackUnsupported,
}

/// Decoupled host-view presentation contract (INV-04).
///
/// Implementations:
/// - `HeadlessTextureSurface` (`panegrid-gpu`): deterministic offscreen texture + readback.
/// - `WebGpuSurface` (`panegrid-wasm` / `@panegrid/react`): browser canvas WebGPU surface.
/// - `DawnSurface` (`panegrid-ffi` / `@panegrid/native`): RN 0.81+ `react-native-webgpu` Dawn
///   surface with optional Skia Graphite `importDevice` zero-copy sharing.
pub trait PresentationSurface {
    fn capabilities(&self) -> SurfaceCapabilities;
    fn config(&self) -> SurfaceConfig;
    fn size(&self) -> (u32, u32) {
        let cfg = self.config();
        (cfg.width, cfg.height)
    }
    fn lifecycle_state(&self) -> AppLifecycleState;
    fn set_lifecycle_state(&mut self, state: AppLifecycleState);
    fn is_paused(&self) -> bool {
        self.lifecycle_state() != AppLifecycleState::Active
    }
    fn resize(&mut self, width: u32, height: u32) -> std::result::Result<(), SurfaceError>;
    fn acquire_frame(&mut self) -> std::result::Result<SurfaceFrame, SurfaceError>;
    fn present(&mut self, frame: SurfaceFrame) -> std::result::Result<(), SurfaceError>;
    fn readback_rgba8(&mut self) -> std::result::Result<Vec<u8>, SurfaceError> {
        Err(SurfaceError::ReadbackUnsupported)
    }
}
