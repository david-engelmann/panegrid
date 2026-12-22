//! Offscreen `HeadlessTextureSurface` implementing `PresentationSurface` for
//! deterministic CI rendering, SSIM golden checks, and PNG export.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::mpsc;

use panegrid_core::{
    AppLifecycleState, PixelFormat, PresentationSurface, SurfaceCapabilities, SurfaceConfig,
    SurfaceError, SurfaceFrame,
};

/// Convert an IEEE 754 binary16 bit pattern (`f16`) to `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        let bits32 = (sign << 31) | (((e + 127) as u32) << 23) | (f << 13);
        f32::from_bits(bits32)
    } else if exp == 31 {
        let bits32 = (sign << 31) | (0xFFu32 << 23) | (frac << 13);
        f32::from_bits(bits32)
    } else {
        let bits32 = (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13);
        f32::from_bits(bits32)
    }
}

pub(crate) fn to_wgpu_format(fmt: PixelFormat) -> wgpu::TextureFormat {
    match fmt {
        PixelFormat::Rgba8UnormSrgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        PixelFormat::Bgra8UnormSrgb => wgpu::TextureFormat::Bgra8UnormSrgb,
        PixelFormat::Rgba16Float => wgpu::TextureFormat::Rgba16Float,
    }
}

fn bytes_per_pixel(fmt: PixelFormat) -> usize {
    match fmt {
        PixelFormat::Rgba8UnormSrgb | PixelFormat::Bgra8UnormSrgb => 4,
        PixelFormat::Rgba16Float => 8,
    }
}

fn align_up(value: u32, align: u32) -> u32 {
    value.div_ceil(align) * align
}

/// Deterministic offscreen WebGPU texture surface for headless CI and PNG snapshots.
pub struct HeadlessTextureSurface {
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: SurfaceConfig,
    lifecycle: AppLifecycleState,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    next_frame_id: u64,
    presented_frames: u64,
}

impl HeadlessTextureSurface {
    /// Creates a new offscreen texture surface backed by `device` and `queue`.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: SurfaceConfig,
    ) -> Result<Self, SurfaceError> {
        if config.width == 0 || config.height == 0 {
            return Err(SurfaceError::InvalidDimensions {
                width: config.width,
                height: config.height,
            });
        }
        let texture = create_target_texture(&device, config.width, config.height, config.format);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Self {
            device,
            queue,
            config,
            lifecycle: AppLifecycleState::Active,
            texture,
            view,
            next_frame_id: 1,
            presented_frames: 0,
        })
    }

    /// Returns the active texture view for render passes.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Returns the number of frames explicitly presented via `present()`.
    pub fn presented_frames(&self) -> u64 {
        self.presented_frames
    }
}

fn create_target_texture(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: PixelFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("panegrid_headless_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: to_wgpu_format(format),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl PresentationSurface for HeadlessTextureSurface {
    fn capabilities(&self) -> SurfaceCapabilities {
        SurfaceCapabilities {
            backend_name: "wgpu-headless".to_string(),
            supports_rgba16float: true,
            supports_zero_copy_arrow: true,
            supports_skia_graphite_import: false,
            supports_readback: true,
            requires_explicit_present: self.config.explicit_present,
        }
    }

    fn config(&self) -> SurfaceConfig {
        self.config
    }

    fn lifecycle_state(&self) -> AppLifecycleState {
        self.lifecycle
    }

    fn set_lifecycle_state(&mut self, state: AppLifecycleState) {
        self.lifecycle = state;
    }

    fn resize(&mut self, width: u32, height: u32) -> Result<(), SurfaceError> {
        if width == 0 || height == 0 {
            return Err(SurfaceError::InvalidDimensions { width, height });
        }
        self.config.width = width;
        self.config.height = height;
        self.texture = create_target_texture(&self.device, width, height, self.config.format);
        self.view = self
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        Ok(())
    }

    fn acquire_frame(&mut self) -> Result<SurfaceFrame, SurfaceError> {
        if self.lifecycle != AppLifecycleState::Active {
            return Err(SurfaceError::Paused(self.lifecycle));
        }
        let frame_id = self.next_frame_id;
        self.next_frame_id += 1;
        Ok(SurfaceFrame {
            frame_id,
            width: self.config.width,
            height: self.config.height,
            format: self.config.format,
        })
    }

    fn present(&mut self, _frame: SurfaceFrame) -> Result<(), SurfaceError> {
        if self.lifecycle != AppLifecycleState::Active {
            return Err(SurfaceError::Paused(self.lifecycle));
        }
        self.presented_frames += 1;
        Ok(())
    }

    fn readback_rgba8(&mut self) -> Result<Vec<u8>, SurfaceError> {
        let w = self.config.width;
        let h = self.config.height;
        let bpp = bytes_per_pixel(self.config.format) as u32;
        let unpadded_bpr = w * bpp;
        let padded_bpr = align_up(unpadded_bpr, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging_size = (padded_bpr as u64) * (h as u64);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_readback_staging"),
            size: staging_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("panegrid_readback_encoder"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| SurfaceError::Backend(format!("device poll failed: {e}")))?;
        rx.recv()
            .map_err(|e| SurfaceError::Backend(format!("map channel closed: {e}")))?
            .map_err(|e| SurfaceError::Backend(format!("buffer map failed: {e}")))?;

        let view = slice
            .get_mapped_range()
            .map_err(|e| SurfaceError::Backend(format!("get_mapped_range failed: {e}")))?;
        let mut rgba = vec![0u8; (w as usize) * (h as usize) * 4];
        for row in 0..(h as usize) {
            let src_start = row * (padded_bpr as usize);
            let dst_start = row * (w as usize) * 4;
            match self.config.format {
                PixelFormat::Rgba8UnormSrgb => {
                    rgba[dst_start..dst_start + (w as usize) * 4]
                        .copy_from_slice(&view[src_start..src_start + (w as usize) * 4]);
                }
                PixelFormat::Bgra8UnormSrgb => {
                    for x in 0..(w as usize) {
                        let s = src_start + x * 4;
                        let d = dst_start + x * 4;
                        rgba[d] = view[s + 2];
                        rgba[d + 1] = view[s + 1];
                        rgba[d + 2] = view[s];
                        rgba[d + 3] = view[s + 3];
                    }
                }
                PixelFormat::Rgba16Float => {
                    for x in 0..(w as usize) {
                        let s = src_start + x * 8;
                        let d = dst_start + x * 4;
                        for ch in 0..4 {
                            let hbits =
                                u16::from_le_bytes([view[s + ch * 2], view[s + ch * 2 + 1]]);
                            let lin = f16_to_f32(hbits).clamp(0.0, 1.0);
                            rgba[d + ch] = (lin * 255.0).round() as u8;
                        }
                    }
                }
            }
        }
        drop(view);
        staging.unmap();
        Ok(rgba)
    }
}

/// Saves an RGBA8 pixel buffer as a PNG file.
pub fn write_rgba8_png(
    path: &Path,
    rgba: &[u8],
    width: u32,
    height: u32,
) -> Result<(), SurfaceError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| SurfaceError::Backend(format!("create_dir_all failed: {e}")))?;
    }
    let file =
        File::create(path).map_err(|e| SurfaceError::Backend(format!("create png failed: {e}")))?;
    let writer = BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut png_writer = encoder
        .write_header()
        .map_err(|e| SurfaceError::Backend(format!("png header failed: {e}")))?;
    png_writer
        .write_image_data(rgba)
        .map_err(|e| SurfaceError::Backend(format!("png write failed: {e}")))?;
    Ok(())
}
