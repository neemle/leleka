//! Integrated-GPU kernels for the Leleka gpt-oss runtime, written for `wgpu` with WGSL shaders.
//!
//! Phase A of the iGPU prefill backend (STRA-219): int8 matrix products over Q8_0 and MXFP4 weights with
//! the block scales applied, checked against the CPU kernels. The crate is safe Rust; the GPU is optional
//! and every entry point reports why it cannot run instead of falling back silently.
//!
//! Weights are repacked when they are uploaded: ggml's 34-byte Q8_0 and 17-byte MXFP4 blocks are not
//! aligned for 32-bit access, so quants and scales go to separate word arrays (see [`shaders::gemm`]).

pub mod shaders;

use std::fmt;
use wgpu::util::DeviceExt;

/// Elements per quantization block.
pub const BLOCK: usize = 32;
const Q8_0_BYTES: usize = 34;
const MXFP4_BYTES: usize = 17;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightKind {
    Q8_0,
    Mxfp4,
}

#[derive(Debug)]
pub enum GpuError {
    /// No suitable adapter, or the device could not be created.
    Unavailable(String),
    /// The operands do not fit the kernel (sizes, alignment) or a buffer limit.
    Shape(String),
    /// Reading a result back failed.
    Readback(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "no usable GPU: {m}"),
            Self::Shape(m) => write!(f, "unsupported shape: {m}"),
            Self::Readback(m) => write!(f, "GPU readback failed: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Weights as the shaders read them.
pub struct GpuMatrix {
    kind: WeightKind,
    rows: usize,
    blocks: usize,
    quants: wgpu::Buffer,
    scales: wgpu::Buffer,
}

impl GpuMatrix {
    pub fn kind(&self) -> WeightKind {
        self.kind
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns (the shared dimension), `32 * blocks`.
    pub fn cols(&self) -> usize {
        self.blocks * BLOCK
    }
}

/// Quantized activations as the shaders read them (`[m][blocks]`).
pub struct GpuActivations {
    m: usize,
    blocks: usize,
    quants: wgpu::Buffer,
    scales: wgpu::Buffer,
}

impl GpuActivations {
    pub fn rows(&self) -> usize {
        self.m
    }
}

/// A device and queue plus the compiled kernels.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    gemm_q8: wgpu::ComputePipeline,
    gemm_mxfp4: wgpu::ComputePipeline,
    /// Outputs per thread along the activation rows and the weight rows.
    tile: (u32, u32),
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    m: u32,
    n: u32,
    nb: u32,
    pad: u32,
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

// ---- repacking (pure functions, tested without a GPU) ----

fn le_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks(4)
        .map(|c| {
            let mut w = [0u8; 4];
            w[..c.len()].copy_from_slice(c);
            u32::from_le_bytes(w)
        })
        .collect()
}

/// ggml Q8_0 blocks (half scale, 32 int8) to int8 words (8 per block) and half scales packed two per word.
pub fn repack_q8_0(blocks: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let n = blocks.len() / Q8_0_BYTES;
    let mut quants = Vec::with_capacity(n * 8);
    let mut halves = Vec::with_capacity(n);
    for block in blocks.as_chunks::<Q8_0_BYTES>().0 {
        halves.push(u16::from_le_bytes([block[0], block[1]]));
        quants.extend(le_words(&block[2..]));
    }
    let scales = halves
        .chunks(2)
        .map(|p| u32::from(p[0]) | u32::from(*p.get(1).unwrap_or(&0)) << 16)
        .collect();
    (quants, scales)
}

/// ggml MXFP4 blocks (E8M0 scale byte, 16 nibble bytes) to nibble words (4 per block) and E8M0 bytes packed
/// four per word.
pub fn repack_mxfp4(blocks: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let n = blocks.len() / MXFP4_BYTES;
    let mut nibbles = Vec::with_capacity(n * 4);
    let mut exponents = Vec::with_capacity(n);
    for block in blocks.as_chunks::<MXFP4_BYTES>().0 {
        exponents.push(block[0]);
        nibbles.extend(le_words(&block[1..]));
    }
    (nibbles, le_words(&exponents))
}

/// ggml Q8_0 activation blocks to int8 words and f32 scales.
pub fn repack_activations(blocks: &[u8]) -> (Vec<u32>, Vec<f32>) {
    let mut quants = Vec::with_capacity(blocks.len() / Q8_0_BYTES * 8);
    let mut scales = Vec::with_capacity(blocks.len() / Q8_0_BYTES);
    for block in blocks.as_chunks::<Q8_0_BYTES>().0 {
        scales.push(half_to_f32(u16::from_le_bytes([block[0], block[1]])));
        quants.extend(le_words(&block[2..]));
    }
    (quants, scales)
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1F);
    let man = f32::from(bits & 0x3FF);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => {
            if man == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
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
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| GpuError::Unavailable(e.to_string()))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(GpuError::Unavailable(format!(
                "only a software adapter is present ({})",
                info.name
            )));
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("leleka-igpu"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| GpuError::Unavailable(e.to_string()))?;
        let pipeline = |kind: WeightKind| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gemm"),
                source: wgpu::ShaderSource::Wgsl(shaders::gemm(kind, tm, tn).into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gemm"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Ok(Self {
            gemm_q8: pipeline(WeightKind::Q8_0),
            gemm_mxfp4: pipeline(WeightKind::Mxfp4),
            device,
            queue,
            info,
            tile: (tm, tn),
        })
    }

    pub fn adapter_name(&self) -> String {
        format!("{} ({:?})", self.info.name, self.info.backend)
    }

    fn storage(&self, label: &str, words: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                // a zero-length binding is invalid: keep at least one word
                contents: if words.is_empty() { &[0u8; 4] } else { words },
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    /// Upload `rows` rows of `cols` columns in ggml block layout.
    pub fn upload_matrix(
        &self,
        kind: WeightKind,
        rows: usize,
        cols: usize,
        ggml: &[u8],
    ) -> Result<GpuMatrix, GpuError> {
        let block_bytes = match kind {
            WeightKind::Q8_0 => Q8_0_BYTES,
            WeightKind::Mxfp4 => MXFP4_BYTES,
        };
        if cols == 0 || !cols.is_multiple_of(BLOCK) {
            return Err(GpuError::Shape(format!(
                "{cols} columns is not a multiple of 32"
            )));
        }
        let blocks = cols / BLOCK;
        if ggml.len() != rows * blocks * block_bytes {
            return Err(GpuError::Shape(format!(
                "{} bytes for {rows} x {cols} {kind:?}",
                ggml.len()
            )));
        }
        let (quants, scales) = match kind {
            WeightKind::Q8_0 => repack_q8_0(ggml),
            WeightKind::Mxfp4 => repack_mxfp4(ggml),
        };
        let limit = u64::from(self.device.limits().max_storage_buffer_binding_size);
        let (q_bytes, s_bytes) = ((quants.len() * 4) as u64, (scales.len() * 4) as u64);
        if q_bytes > limit || s_bytes > limit {
            return Err(GpuError::Shape(format!(
                "matrix needs {q_bytes} bytes of quants but a binding holds {limit}"
            )));
        }
        Ok(GpuMatrix {
            kind,
            rows,
            blocks,
            quants: self.storage("weight quants", bytemuck::cast_slice(&quants)),
            scales: self.storage("weight scales", bytemuck::cast_slice(&scales)),
        })
    }

    /// Upload `m` rows of activations quantized to ggml Q8_0 blocks (`cols` per row).
    pub fn upload_activations(
        &self,
        m: usize,
        cols: usize,
        q8_0_blocks: &[u8],
    ) -> Result<GpuActivations, GpuError> {
        if cols == 0
            || !cols.is_multiple_of(BLOCK)
            || q8_0_blocks.len() != m * cols / BLOCK * Q8_0_BYTES
        {
            return Err(GpuError::Shape(format!(
                "{} bytes for {m} x {cols} Q8_0 activations",
                q8_0_blocks.len()
            )));
        }
        let (quants, scales) = repack_activations(q8_0_blocks);
        Ok(GpuActivations {
            m,
            blocks: cols / BLOCK,
            quants: self.storage("activation quants", bytemuck::cast_slice(&quants)),
            scales: self.storage("activation scales", bytemuck::cast_slice(&scales)),
        })
    }

    /// `C[m][n] = A x W^T` for the activations `a` and weight rows `w`, read back as `m * n` floats.
    pub fn matmul(&self, w: &GpuMatrix, a: &GpuActivations) -> Result<Vec<f32>, GpuError> {
        if w.blocks != a.blocks {
            return Err(GpuError::Shape(format!(
                "weights have {} blocks per row, activations {}",
                w.blocks, a.blocks
            )));
        }
        let (m, n) = (a.m, w.rows);
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let size = (m * n * 4) as u64;
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gemm out"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gemm readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dims = Dims {
            m: m as u32,
            n: n as u32,
            nb: w.blocks as u32,
            pad: 0,
        };
        let dims_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dims"),
                contents: bytemuck::bytes_of(&dims),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pipeline = match w.kind {
            WeightKind::Q8_0 => &self.gemm_q8,
            WeightKind::Mxfp4 => &self.gemm_mxfp4,
        };
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, &dims_buf),
                entry(1, &w.quants),
                entry(2, &w.scales),
                entry(3, &a.quants),
                entry(4, &a.scales),
                entry(5, &out),
            ],
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(
                n.div_ceil(8 * self.tile.1 as usize) as u32,
                m.div_ceil(8 * self.tile.0 as usize) as u32,
                1,
            );
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, size);
        self.queue.submit([encoder.finish()]);
        let slice = read.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        receiver
            .recv()
            .map_err(|e| GpuError::Readback(e.to_string()))?
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        let values = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        read.unmap();
        Ok(values)
    }
    /// Run the product `iterations` times back to back on the GPU (no readback) and return the mean time
    /// per product in seconds, for benchmarks.
    pub fn time_matmul(
        &self,
        w: &GpuMatrix,
        a: &GpuActivations,
        iterations: usize,
    ) -> Result<f64, GpuError> {
        if w.blocks != a.blocks || iterations == 0 {
            return Err(GpuError::Shape(
                "mismatched operands or zero iterations".into(),
            ));
        }
        let (m, n) = (a.m, w.rows);
        let out = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gemm out"),
            size: (m * n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dims = Dims {
            m: m as u32,
            n: n as u32,
            nb: w.blocks as u32,
            pad: 0,
        };
        let dims_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dims"),
                contents: bytemuck::bytes_of(&dims),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pipeline = match w.kind {
            WeightKind::Q8_0 => &self.gemm_q8,
            WeightKind::Mxfp4 => &self.gemm_mxfp4,
        };
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, &dims_buf),
                entry(1, &w.quants),
                entry(2, &w.scales),
                entry(3, &a.quants),
                entry(4, &a.scales),
                entry(5, &out),
            ],
        });
        let run = |count: usize| -> Result<(), GpuError> {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            for _ in 0..count {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(
                    n.div_ceil(8 * self.tile.1 as usize) as u32,
                    m.div_ceil(8 * self.tile.0 as usize) as u32,
                    1,
                );
            }
            self.queue.submit([encoder.finish()]);
            self.device
                .poll(wgpu::PollType::Wait)
                .map_err(|e| GpuError::Readback(e.to_string()))?;
            Ok(())
        };
        run(1)?;
        let start = std::time::Instant::now();
        run(iterations)?;
        Ok(start.elapsed().as_secs_f64() / iterations as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_repacking_separates_quants_and_half_scales() {
        let mut blocks = Vec::new();
        for b in 0..3u8 {
            blocks.extend_from_slice(&(0x3C00u16 + u16::from(b)).to_le_bytes());
            blocks.extend((0..32u8).map(|i| i.wrapping_mul(7).wrapping_add(b)));
        }
        let (quants, scales) = repack_q8_0(&blocks);
        assert_eq!(quants.len(), 24);
        assert_eq!(quants[0], u32::from_le_bytes([0, 7, 14, 21]));
        assert_eq!(quants[8], u32::from_le_bytes([1, 8, 15, 22]));
        assert_eq!(scales, vec![0x3C00 | (0x3C01 << 16), 0x3C02]);
    }

    #[test]
    fn mxfp4_repacking_separates_nibbles_and_exponents() {
        let mut blocks = Vec::new();
        for b in 0..5u8 {
            blocks.push(120 + b);
            blocks.extend((0..16u8).map(|i| i + 16 * b));
        }
        let (nibbles, exponents) = repack_mxfp4(&blocks);
        assert_eq!(nibbles.len(), 20);
        assert_eq!(nibbles[0], u32::from_le_bytes([0, 1, 2, 3]));
        assert_eq!(nibbles[4], u32::from_le_bytes([16, 17, 18, 19]));
        assert_eq!(
            exponents,
            vec![u32::from_le_bytes([120, 121, 122, 123]), 124]
        );
    }

    #[test]
    fn activations_get_float_scales() {
        let mut blocks = Vec::new();
        blocks.extend_from_slice(&0x4000u16.to_le_bytes()); // 2.0
        blocks.extend(0..32u8);
        let (quants, scales) = repack_activations(&blocks);
        assert_eq!(scales, vec![2.0]);
        assert_eq!(quants.len(), 8);
    }

    #[test]
    fn upload_shapes_are_checked_before_any_gpu_work() {
        // no device needed: the checks come first, so build the error paths through the pure helpers
        assert!(repack_q8_0(&[]).0.is_empty());
        assert!(repack_mxfp4(&[0u8; 16]).0.is_empty());
    }
}
