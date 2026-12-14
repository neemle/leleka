//! The device, its buffers and pipelines, and construction of both.

use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};

use super::{Buf, DeviceExt, GpuError, WeightKind, shaders};

/// Handles to the process device and queue plus this value's compiled kernels.
pub struct Gpu {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) info: wgpu::AdapterInfo,
    pub(super) gemm_q8: wgpu::ComputePipeline,
    pub(super) gemm_mxfp4: wgpu::ComputePipeline,
    pub(super) gemm_moe: wgpu::ComputePipeline,
    pub(super) quantize: wgpu::ComputePipeline,
    pub(super) swiglu_quant: wgpu::ComputePipeline,
    pub(super) router: wgpu::ComputePipeline,
    pub(super) moe_combine: wgpu::ComputePipeline,
    pub(super) rmsnorm_quant: wgpu::ComputePipeline,
    pub(super) rope: wgpu::ComputePipeline,
    pub(super) kv_store: wgpu::ComputePipeline,
    pub(super) attention: wgpu::ComputePipeline,
    /// Stands in for the bias binding when a product has none.
    pub(super) no_bias: wgpu::Buffer,
    /// Outputs per thread along the activation rows and the weight rows.
    pub(super) tile: (u32, u32),
    /// Outputs per thread of the grouped expert products (their own tile: rows per expert are few).
    pub(super) moe_tile: (u32, u32),
    /// Set when the process device is lost.
    lost: Arc<AtomicBool>,
}

/// The process device outlives this value, so what it wrote and never submitted would stay allocated: dropping
/// it submits that and waits, which frees the staging copies and the buffers already dropped. A lost device is
/// left alone, and no device failure unwinds out of the drop.
impl Drop for Gpu {
    fn drop(&mut self) {
        release_unless_lost(&self.lost, || {
            self.queue.submit([]);
            let _ = self.device.poll(wgpu::PollType::Wait);
        });
    }
}

/// Runs `flush_and_wait` unless the device is marked `lost`, and keeps a panic of it inside.
pub(super) fn release_unless_lost(lost: &AtomicBool, flush_and_wait: impl FnOnce()) {
    if !lost.load(Ordering::Acquire) {
        contain(flush_and_wait);
    }
}

/// Runs `call` and keeps a panic inside: wgpu reports a device failure met by `poll` by panicking, and neither
/// a drop nor an open may pass that on. The panic hook has printed the message by then.
fn contain(call: impl FnOnce()) {
    let _ = panic::catch_unwind(AssertUnwindSafe(call));
}

/// Workgroup counts for `threads` threads in workgroups of `wg`, split over two dimensions when the count
/// exceeds the 65535 limit of one (shaders recover the flat group index as `y * num_workgroups.x + x`).
pub(super) fn groups_1d(threads: usize, wg: usize) -> (u32, u32, u32) {
    let total = threads.div_ceil(wg).max(1);
    let x = total.min(65535);
    (x as u32, total.div_ceil(x) as u32, 1)
}

pub(super) fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub(super) const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// Experiment hook: `LELEKA_IGPU_MOE_TILE=TMxTN` sets the expert kernel's tile, else it is `tm` x `tn`.
fn moe_tile_from_env(tm: u32, tn: u32) -> (u32, u32) {
    crate::settings::moe_tile().unwrap_or((tm, tn))
}

/// The stand-in binding for a product without bias.
fn no_bias_buffer(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("no bias"),
        contents: &[0u8; 16],
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// Handles to the process device, its queue and adapter, and the mark wgpu sets when the device is lost.
type Opened = (
    wgpu::Device,
    wgpu::Queue,
    wgpu::AdapterInfo,
    Arc<AtomicBool>,
);

/// The one device of the process, opened on first use and never destroyed: the NVIDIA driver crashes or
/// deadlocks when several threads create and destroy instances or devices. A failed open stays failed, and a
/// lost device stays lost, for the life of the process.
static DEVICE: LazyLock<Result<Opened, String>> = LazyLock::new(request_device);

/// The high-performance adapter (never a software one) and a device with its limits.
fn request_device() -> Result<Opened, String> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        return Err(format!(
            "only a software adapter is present ({})",
            info.name
        ));
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("leleka-igpu"),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    let lost = Arc::new(AtomicBool::new(false));
    let mark = Arc::clone(&lost);
    device.set_device_lost_callback(move |_, _| mark.store(true, Ordering::Release));
    Ok((device, queue, info, lost))
}

/// The process device, as handles of its own for one [`Gpu`], unless it is lost. The poll lets wgpu notice a
/// loss that no call has met yet.
fn open_device() -> Result<Opened, GpuError> {
    let opened = DEVICE
        .as_ref()
        .map_err(|e| GpuError::Unavailable(e.clone()))?;
    let (device, _, _, lost) = opened;
    contain(|| {
        let _ = device.poll(wgpu::PollType::Poll);
    });
    if lost.load(Ordering::Acquire) {
        return Err(GpuError::Unavailable("the device is lost".to_owned()));
    }
    Ok(opened.clone())
}

/// A compute pipeline for the WGSL `source`, entry point `main`.
fn compute_pipeline(device: &wgpu::Device, label: &str, source: String) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl Gpu {
    /// Open the high-performance adapter (Vulkan or DX12) and compile the kernels.
    pub fn new() -> Result<Self, GpuError> {
        Self::with_tile(shaders::TILE_M, shaders::TILE_N)
    }

    /// As [`Gpu::new`] with `tm` x `tn` outputs per thread (each 1 to 8; a workgroup is 8 x 8 threads).
    pub fn with_tile(tm: u32, tn: u32) -> Result<Self, GpuError> {
        if !(1..=8).contains(&tm) || !(1..=8).contains(&tn) {
            return Err(GpuError::Shape(format!("tile {tm}x{tn} is outside 1..=8")));
        }
        let moe_tile = moe_tile_from_env(tm, tn);
        let moe_gemm = shaders::gemm(WeightKind::Mxfp4, moe_tile.0, moe_tile.1, true);
        let (device, queue, info, lost) = open_device()?;
        let pipeline = |label: &str, source: String| compute_pipeline(&device, label, source);
        let no_bias = no_bias_buffer(&device);
        Ok(Self {
            gemm_q8: pipeline("gemm q8_0", shaders::gemm(WeightKind::Q8_0, tm, tn, false)),
            gemm_mxfp4: pipeline("gemm mxfp4", shaders::gemm(WeightKind::Mxfp4, tm, tn, false)),
            gemm_moe: pipeline("gemm moe mxfp4", moe_gemm),
            quantize: pipeline("quantize", shaders::with_helpers(shaders::QUANTIZE)),
            swiglu_quant: pipeline("swiglu quant", shaders::with_helpers(shaders::SWIGLU_QUANT)),
            router: pipeline("router", shaders::ROUTER.to_owned()),
            moe_combine: pipeline("moe combine", shaders::MOE_COMBINE.to_owned()),
            rmsnorm_quant: pipeline("rmsnorm quant", shaders::with_helpers(shaders::RMSNORM_QUANT)),
            rope: pipeline("rope", shaders::ROPE.to_owned()),
            kv_store: pipeline("kv store", shaders::KV_STORE.to_owned()),
            attention: pipeline("attention", shaders::ATTENTION.to_owned()),
            no_bias,
            device,
            queue,
            info,
            tile: (tm, tn),
            moe_tile,
            lost,
        })
    }

    pub fn adapter_name(&self) -> String {
        format!("{} ({:?})", self.info.name, self.info.backend)
    }

    pub(super) fn storage(&self, label: &str, words: &[u8]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            // a zero-length binding is invalid: keep at least one word
            contents: if words.is_empty() { &[0u8; 4] } else { words },
            usage: STORAGE,
        })
    }

    // ---- device buffers ----

    pub fn buf_f32(&self, data: &[f32]) -> Buf {
        Buf {
            buffer: self.storage("f32 buffer", bytemuck::cast_slice(data)),
            len: data.len(),
        }
    }

    pub fn buf_u32(&self, data: &[u32]) -> Buf {
        Buf {
            buffer: self.storage("u32 buffer", bytemuck::cast_slice(data)),
            len: data.len(),
        }
    }

    pub fn zeros(&self, len: usize) -> Buf {
        Buf {
            buffer: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("zeroed buffer"),
                size: (len.max(1) * 4) as u64,
                usage: STORAGE,
                mapped_at_creation: false,
            }),
            len,
        }
    }
}
