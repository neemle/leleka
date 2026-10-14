//! Integrated-GPU kernels for the Leleka gpt-oss runtime, written for `wgpu` with WGSL shaders.
//!
//! STRA-219: a prefill backend. Phase A gave int8 matrix products over Q8_0 and MXFP4 weights with the block
//! scales applied; phase B adds device-resident buffers, a [`Recorder`] that batches kernel launches into one
//! submission, and the layer's other kernels, each checked against the CPU decoder. The crate is safe Rust;
//! the GPU is optional and every entry point reports why it cannot run instead of falling back silently.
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

/// A device-resident array of 32-bit values (floats or words).
pub struct Buf {
    buffer: wgpu::Buffer,
    len: usize,
}

impl Buf {
    /// Number of 32-bit elements.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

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

/// Quantized activations as the shaders read them (`[m][blocks]`): int8 words and f32 block scales.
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

    pub fn blocks(&self) -> usize {
        self.blocks
    }
}

/// A device and queue plus the compiled kernels.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    gemm_q8: wgpu::ComputePipeline,
    gemm_mxfp4: wgpu::ComputePipeline,
    gemm_moe: wgpu::ComputePipeline,
    quantize: wgpu::ComputePipeline,
    swiglu_quant: wgpu::ComputePipeline,
    router: wgpu::ComputePipeline,
    moe_combine: wgpu::ComputePipeline,
    rmsnorm_quant: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    kv_store: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    /// Stands in for the bias binding when a product has none.
    no_bias: wgpu::Buffer,
    /// Outputs per thread along the activation rows and the weight rows.
    tile: (u32, u32),
    /// Outputs per thread of the grouped expert products (their own tile: rows per expert are few).
    moe_tile: (u32, u32),
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Dims {
    m: u32,
    n: u32,
    nb: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NormParams {
    m: u32,
    e: u32,
    nb: u32,
    eps: f32,
}

/// What attention needs to know about its operands (see [`Recorder::attention`]).
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    /// Tokens in this batch, at positions `pos0..pos0 + m`.
    pub m: usize,
    pub pos0: usize,
    /// Sliding-window length, or 0 for full attention.
    pub window: usize,
    /// KV width (`kv heads * 64`) and query width (`heads * 64`).
    pub kv_width: usize,
    pub q_width: usize,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttentionParams {
    m: u32,
    pos0: u32,
    window: u32,
    kw: u32,
    qw: u32,
    scale: f32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Quad {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

/// Experts the router chooses among, and how many it picks per token (gpt-oss-20b).
pub const ROUTER_EXPERTS: usize = 32;
pub const ROUTER_USED: usize = 4;

/// The activation's two constants (`alpha`, `limit`).
#[derive(Clone, Copy, Debug)]
pub struct SwigluParams {
    pub alpha: f32,
    pub limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SwigluUniform {
    rows: u32,
    n: u32,
    nb: u32,
    alpha: f32,
    limit: f32,
    pad: [u32; 3],
}

/// Which tokens go to which expert for one layer, laid out for the grouped products: entries (a token's
/// choice of an expert) sorted by expert, tokens ascending within an expert, cut into tiles of at most one
/// workgroup's rows.
pub struct MoePlan {
    tiles: Buf,
    rowmap: Buf,
    entry_of: Buf,
    tile_count: usize,
    entries: usize,
    experts: usize,
    tokens: usize,
    used: usize,
}

impl MoePlan {
    /// Number of (token, expert) entries.
    pub fn entries(&self) -> usize {
        self.entries
    }

    /// Row counts per expert, for tests and diagnostics.
    pub fn tiles(&self) -> usize {
        self.tile_count
    }
}

/// Workgroup counts for `threads` threads in workgroups of `wg`, split over two dimensions when the count
/// exceeds the 65535 limit of one (shaders recover the flat group index as `y * num_workgroups.x + x`).
fn groups_1d(threads: usize, wg: usize) -> (u32, u32, u32) {
    let total = threads.div_ceil(wg).max(1);
    let x = total.min(65535);
    (x as u32, total.div_ceil(x) as u32, 1)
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

/// Blocks per thread's share of a repack, a multiple of 4 so that packed scale words never straddle two
/// shares; 0 means "do it on this thread" (small inputs).
fn repack_share(blocks: usize) -> usize {
    const SERIAL_BELOW: usize = 1 << 14;
    if blocks < SERIAL_BELOW {
        return 0;
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    blocks.div_ceil(threads).next_multiple_of(4)
}

fn q8_0_share(blocks: &[u8], quants: &mut [u32], scales: &mut [u32]) {
    let n = blocks.len() / Q8_0_BYTES;
    for (i, block) in blocks.as_chunks::<Q8_0_BYTES>().0.iter().enumerate() {
        let half = u32::from(u16::from_le_bytes([block[0], block[1]]));
        scales[i / 2] |= half << (16 * (i % 2));
        for (j, word) in block[2..].as_chunks::<4>().0.iter().enumerate() {
            quants[i * 8 + j] = u32::from_le_bytes(*word);
        }
    }
    debug_assert!(n.div_ceil(2) <= scales.len());
}

/// ggml Q8_0 blocks (half scale, 32 int8) to int8 words (8 per block) and half scales packed two per word.
pub fn repack_q8_0(blocks: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let n = blocks.len() / Q8_0_BYTES;
    let blocks = &blocks[..n * Q8_0_BYTES];
    let mut quants = vec![0u32; n * 8];
    let mut scales = vec![0u32; n.div_ceil(2)];
    let share = repack_share(n);
    if share == 0 {
        q8_0_share(blocks, &mut quants, &mut scales);
    } else {
        std::thread::scope(|scope| {
            for ((b, q), s) in blocks
                .chunks(share * Q8_0_BYTES)
                .zip(quants.chunks_mut(share * 8))
                .zip(scales.chunks_mut(share / 2))
            {
                scope.spawn(move || q8_0_share(b, q, s));
            }
        });
    }
    (quants, scales)
}

fn mxfp4_share(blocks: &[u8], nibbles: &mut [u32], exponents: &mut [u32]) {
    for (i, block) in blocks.as_chunks::<MXFP4_BYTES>().0.iter().enumerate() {
        exponents[i / 4] |= u32::from(block[0]) << (8 * (i % 4));
        for (j, word) in block[1..].as_chunks::<4>().0.iter().enumerate() {
            nibbles[i * 4 + j] = u32::from_le_bytes(*word);
        }
    }
}

/// ggml MXFP4 blocks (E8M0 scale byte, 16 nibble bytes) to nibble words (4 per block) and E8M0 bytes packed
/// four per word.
pub fn repack_mxfp4(blocks: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let n = blocks.len() / MXFP4_BYTES;
    let blocks = &blocks[..n * MXFP4_BYTES];
    let mut nibbles = vec![0u32; n * 4];
    let mut exponents = vec![0u32; n.div_ceil(4)];
    let share = repack_share(n);
    if share == 0 {
        mxfp4_share(blocks, &mut nibbles, &mut exponents);
    } else {
        std::thread::scope(|scope| {
            for ((b, nb), ex) in blocks
                .chunks(share * MXFP4_BYTES)
                .zip(nibbles.chunks_mut(share * 4))
                .zip(exponents.chunks_mut(share / 4))
            {
                scope.spawn(move || mxfp4_share(b, nb, ex));
            }
        });
    }
    (nibbles, exponents)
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

const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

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
        // experiment hook: LELEKA_IGPU_MOE_TILE=TMxTN
        let moe_tile = std::env::var("LELEKA_IGPU_MOE_TILE")
            .ok()
            .and_then(|s| {
                let (a, b) = s.split_once('x')?;
                Some((a.parse().ok()?, b.parse().ok()?))
            })
            .unwrap_or((tm, tn));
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
        let pipeline = |label: &str, source: String| {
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
        };
        let no_bias = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("no bias"),
            contents: &[0u8; 16],
            usage: wgpu::BufferUsages::STORAGE,
        });
        Ok(Self {
            gemm_q8: pipeline("gemm q8_0", shaders::gemm(WeightKind::Q8_0, tm, tn, false)),
            gemm_mxfp4: pipeline(
                "gemm mxfp4",
                shaders::gemm(WeightKind::Mxfp4, tm, tn, false),
            ),
            gemm_moe: pipeline(
                "gemm moe mxfp4",
                shaders::gemm(WeightKind::Mxfp4, moe_tile.0, moe_tile.1, true),
            ),
            quantize: pipeline("quantize", shaders::with_helpers(shaders::QUANTIZE)),
            swiglu_quant: pipeline("swiglu quant", shaders::with_helpers(shaders::SWIGLU_QUANT)),
            router: pipeline("router", shaders::ROUTER.to_owned()),
            moe_combine: pipeline("moe combine", shaders::MOE_COMBINE.to_owned()),
            rmsnorm_quant: pipeline(
                "rmsnorm quant",
                shaders::with_helpers(shaders::RMSNORM_QUANT),
            ),
            rope: pipeline("rope", shaders::ROPE.to_owned()),
            kv_store: pipeline("kv store", shaders::KV_STORE.to_owned()),
            attention: pipeline("attention", shaders::ATTENTION.to_owned()),
            no_bias,
            device,
            queue,
            info,
            tile: (tm, tn),
            moe_tile,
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

    fn read_bytes(
        &self,
        buffer: &wgpu::Buffer,
        offset: usize,
        bytes: usize,
    ) -> Result<Vec<u8>, GpuError> {
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, offset as u64, &read, 0, bytes as u64);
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
        let data = slice.get_mapped_range().to_vec();
        read.unmap();
        Ok(data)
    }

    pub fn read_f32(&self, buf: &Buf) -> Result<Vec<f32>, GpuError> {
        Ok(
            bytemuck::cast_slice(&self.read_bytes(&buf.buffer, 0, buf.len.max(1) * 4)?)[..buf.len]
                .to_vec(),
        )
    }

    /// `count` floats of `buf` starting at element `first`.
    pub fn read_f32_at(&self, buf: &Buf, first: usize, count: usize) -> Result<Vec<f32>, GpuError> {
        if first + count > buf.len || count == 0 {
            return Err(GpuError::Shape(format!(
                "reading {count} floats at {first} of {}",
                buf.len
            )));
        }
        Ok(bytemuck::cast_slice(&self.read_bytes(&buf.buffer, first * 4, count * 4)?).to_vec())
    }

    /// `count` words of `buf` starting at element `first`.
    pub fn read_u32_at(&self, buf: &Buf, first: usize, count: usize) -> Result<Vec<u32>, GpuError> {
        if first + count > buf.len || count == 0 {
            return Err(GpuError::Shape(format!(
                "reading {count} words at {first} of {}",
                buf.len
            )));
        }
        Ok(bytemuck::cast_slice(&self.read_bytes(&buf.buffer, first * 4, count * 4)?).to_vec())
    }

    /// Overwrite words of `buf` starting at element `first`.
    pub fn write_u32(&self, buf: &Buf, first: usize, data: &[u32]) -> Result<(), GpuError> {
        if first + data.len() > buf.len {
            return Err(GpuError::Shape(format!(
                "writing {} words at {first} of {}",
                data.len(),
                buf.len
            )));
        }
        if !data.is_empty() {
            self.queue
                .write_buffer(&buf.buffer, (first * 4) as u64, bytemuck::cast_slice(data));
        }
        Ok(())
    }

    pub fn read_u32(&self, buf: &Buf) -> Result<Vec<u32>, GpuError> {
        Ok(
            bytemuck::cast_slice(&self.read_bytes(&buf.buffer, 0, buf.len.max(1) * 4)?)[..buf.len]
                .to_vec(),
        )
    }

    /// The int8 words and f32 block scales of device-resident activations.
    pub fn read_activations(&self, a: &GpuActivations) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        let quants = self.read_bytes(&a.quants, 0, a.m * a.blocks * 8 * 4)?;
        let scales = self.read_bytes(&a.scales, 0, a.m * a.blocks * 4)?;
        Ok((
            bytemuck::cast_slice(&quants).to_vec(),
            bytemuck::cast_slice(&scales).to_vec(),
        ))
    }

    // ---- weights and activations ----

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

    /// Empty activations for `m` rows of `cols` columns, to be filled by a kernel.
    pub fn new_activations(&self, m: usize, cols: usize) -> Result<GpuActivations, GpuError> {
        if m == 0 || cols == 0 || !cols.is_multiple_of(BLOCK) {
            return Err(GpuError::Shape(format!("{m} x {cols} activations")));
        }
        let blocks = cols / BLOCK;
        Ok(GpuActivations {
            m,
            blocks,
            quants: self.zeros(m * blocks * 8).buffer,
            scales: self.zeros(m * blocks).buffer,
        })
    }

    /// Group the router's choices (`chosen[t * used + slot]` = expert of token `t`'s `slot`) by expert for the
    /// grouped products.
    pub fn plan_moe(
        &self,
        chosen: &[u32],
        used: usize,
        experts: usize,
    ) -> Result<MoePlan, GpuError> {
        if used == 0
            || !chosen.len().is_multiple_of(used)
            || chosen.iter().any(|e| *e as usize >= experts)
        {
            return Err(GpuError::Shape(format!(
                "{} choices for {used} slots and {experts} experts",
                chosen.len()
            )));
        }
        let tokens = chosen.len() / used;
        let mut per_expert: Vec<Vec<u32>> = vec![Vec::new(); experts];
        for (i, expert) in chosen.iter().enumerate() {
            per_expert[*expert as usize].push((i / used) as u32);
        }
        let rows_per_tile = 8 * self.moe_tile.0 as usize;
        let mut rowmap = Vec::with_capacity(chosen.len());
        let mut tiles = Vec::new();
        let mut first = vec![0usize; experts];
        for (expert, list) in per_expert.iter().enumerate() {
            first[expert] = rowmap.len();
            for (c, chunk) in list.chunks(rows_per_tile).enumerate() {
                tiles.extend([
                    expert as u32,
                    (first[expert] + c * rows_per_tile) as u32,
                    chunk.len() as u32,
                    0,
                ]);
            }
            rowmap.extend_from_slice(list);
        }
        let mut next = first.clone();
        let mut entry_of = vec![0u32; chosen.len()];
        for (i, expert) in chosen.iter().enumerate() {
            entry_of[i] = next[*expert as usize] as u32;
            next[*expert as usize] += 1;
        }
        Ok(MoePlan {
            tile_count: tiles.len() / 4,
            tiles: self.buf_u32(&tiles),
            rowmap: self.buf_u32(&rowmap),
            entry_of: self.buf_u32(&entry_of),
            entries: chosen.len(),
            experts,
            tokens,
            used,
        })
    }

    /// A recorder that batches kernel launches into one submission.
    pub fn recorder(&self) -> Recorder<'_> {
        Recorder {
            gpu: self,
            encoder: self.device.create_command_encoder(&Default::default()),
        }
    }

    /// `C[m][n] = A x W^T` for the activations `a` and weight rows `w`, read back as `m * n` floats.
    pub fn matmul(&self, w: &GpuMatrix, a: &GpuActivations) -> Result<Vec<f32>, GpuError> {
        if a.m == 0 || w.rows == 0 {
            return Ok(Vec::new());
        }
        let out = self.zeros(a.m * w.rows);
        let mut rec = self.recorder();
        rec.matmul(w, a, &out, None, false)?;
        rec.submit()?;
        self.read_f32(&out)
    }

    /// Run the product `iterations` times back to back on the GPU (no readback) and return the mean time
    /// per product in seconds, for benchmarks.
    pub fn time_matmul(
        &self,
        w: &GpuMatrix,
        a: &GpuActivations,
        iterations: usize,
    ) -> Result<f64, GpuError> {
        if iterations == 0 {
            return Err(GpuError::Shape("zero iterations".into()));
        }
        let out = self.zeros(a.m * w.rows);
        let run = |count: usize| -> Result<(), GpuError> {
            let mut rec = self.recorder();
            for _ in 0..count {
                rec.matmul(w, a, &out, None, false)?;
            }
            rec.submit()
        };
        run(1)?;
        let start = std::time::Instant::now();
        run(iterations)?;
        Ok(start.elapsed().as_secs_f64() / iterations as f64)
    }
}

/// Kernel launches recorded for one submission. Nothing runs until [`Recorder::submit`].
pub struct Recorder<'g> {
    gpu: &'g Gpu,
    encoder: wgpu::CommandEncoder,
}

impl Recorder<'_> {
    fn dispatch(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        entries: &[wgpu::BindGroupEntry<'_>],
        groups: (u32, u32, u32),
    ) {
        let bind = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries,
            });
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }

    fn uniform<T: bytemuck::Pod>(&self, value: &T) -> wgpu::Buffer {
        self.gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(value),
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }

    /// `out[m][n] = a x w^T`, plus `bias[n]` when given, plus the previous contents of `out` when
    /// `accumulate` is set (the residual add of a projection).
    pub fn matmul(
        &mut self,
        w: &GpuMatrix,
        a: &GpuActivations,
        out: &Buf,
        bias: Option<&Buf>,
        accumulate: bool,
    ) -> Result<(), GpuError> {
        self.matmul_rows(w, a, a.m, out, bias, accumulate)
    }

    /// As [`Recorder::matmul`] for the first `m` rows of `a` (scratch activations are sized for the largest
    /// batch).
    pub fn matmul_rows(
        &mut self,
        w: &GpuMatrix,
        a: &GpuActivations,
        m: usize,
        out: &Buf,
        bias: Option<&Buf>,
        accumulate: bool,
    ) -> Result<(), GpuError> {
        if w.blocks != a.blocks || m > a.m {
            return Err(GpuError::Shape(format!(
                "weights have {} blocks per row, activations {}; {m} of {} rows",
                w.blocks, a.blocks, a.m
            )));
        }
        let n = w.rows;
        if m == 0 || out.len < m * n || bias.is_some_and(|b| b.len < n) {
            return Err(GpuError::Shape(format!(
                "output of {} floats or bias too small for {m} x {n}",
                out.len
            )));
        }
        let dims = Dims {
            m: m as u32,
            n: n as u32,
            nb: w.blocks as u32,
            flags: u32::from(bias.is_some()) | (u32::from(accumulate) << 1),
        };
        let dims_buf = self.uniform(&dims);
        let pipeline = match w.kind {
            WeightKind::Q8_0 => &self.gpu.gemm_q8,
            WeightKind::Mxfp4 => &self.gpu.gemm_mxfp4,
        };
        let bias_buffer = bias.map_or(&self.gpu.no_bias, |b| &b.buffer);
        let groups = (
            n.div_ceil(8 * self.gpu.tile.1 as usize) as u32,
            m.div_ceil(8 * self.gpu.tile.0 as usize) as u32,
            1,
        );
        self.dispatch(
            pipeline,
            &[
                entry(0, &dims_buf),
                entry(1, &w.quants),
                entry(2, &w.scales),
                entry(3, &a.quants),
                entry(4, &a.scales),
                entry(5, &out.buffer),
                entry(6, bias_buffer),
            ],
            groups,
        );
        Ok(())
    }

    /// RMSNorm of `x` (`rows` rows of `e` floats) with `weight`, written to `normalized` and quantized to
    /// Q8_0 into `act` (which must have at least `rows` rows and `e` columns).
    #[allow(clippy::too_many_arguments)] // mirrors the kernel's bindings
    pub fn rmsnorm_quant(
        &mut self,
        x: &Buf,
        weight: &Buf,
        eps: f32,
        rows: usize,
        e: usize,
        normalized: &Buf,
        act: &GpuActivations,
    ) -> Result<(), GpuError> {
        if e == 0 || !e.is_multiple_of(BLOCK) || act.m < rows || act.blocks != e / BLOCK {
            return Err(GpuError::Shape(format!(
                "{rows} x {e} norm does not fit the activations ({} x {})",
                act.m,
                act.blocks * BLOCK
            )));
        }
        if x.len < rows * e || normalized.len < rows * e || weight.len < e {
            return Err(GpuError::Shape("a norm buffer is too small".into()));
        }
        let params = self.uniform(&NormParams {
            m: rows as u32,
            e: e as u32,
            nb: (e / BLOCK) as u32,
            eps,
        });
        let pipeline = &self.gpu.rmsnorm_quant;
        let bind = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    entry(0, &params),
                    entry(1, &x.buffer),
                    entry(2, &weight.buffer),
                    entry(3, &normalized.buffer),
                    entry(4, &act.quants),
                    entry(5, &act.scales),
                ],
            });
        let mut pass = self.encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(rows as u32, 1, 1);
        Ok(())
    }

    /// Quantize `rows` rows of `e` floats of `x` to Q8_0 into `act`.
    pub fn quantize(
        &mut self,
        x: &Buf,
        rows: usize,
        e: usize,
        act: &GpuActivations,
    ) -> Result<(), GpuError> {
        if e == 0 || !e.is_multiple_of(BLOCK) || act.m < rows || act.blocks != e / BLOCK {
            return Err(GpuError::Shape(format!("quantize of {rows} x {e}")));
        }
        if x.len < rows * e {
            return Err(GpuError::Shape("a quantize buffer is too small".into()));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.quantize,
            &Quad {
                a: rows as u32,
                b: e as u32,
                c: (e / BLOCK) as u32,
                d: 0,
            },
            &[&x.buffer, &act.quants, &act.scales],
            groups_1d(rows * e / BLOCK, 64),
        );
        Ok(())
    }

    /// The expert activation of `gate` and `up` (`rows` x `n` each) quantized to Q8_0 into `act`.
    pub fn swiglu_quant(
        &mut self,
        gate: &Buf,
        up: &Buf,
        rows: usize,
        n: usize,
        activation: SwigluParams,
        act: &GpuActivations,
    ) -> Result<(), GpuError> {
        if n == 0 || !n.is_multiple_of(BLOCK) || act.m < rows || act.blocks != n / BLOCK {
            return Err(GpuError::Shape(format!("swiglu of {rows} x {n}")));
        }
        if gate.len < rows * n || up.len < rows * n {
            return Err(GpuError::Shape("a swiglu buffer is too small".into()));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.swiglu_quant,
            &SwigluUniform {
                rows: rows as u32,
                n: n as u32,
                nb: (n / BLOCK) as u32,
                alpha: activation.alpha,
                limit: activation.limit,
                pad: [0; 3],
            },
            &[&gate.buffer, &up.buffer, &act.quants, &act.scales],
            groups_1d(rows * n / BLOCK, 64),
        );
        Ok(())
    }

    /// Router logits and top-4 selection for 32 experts: `ids` and `weights` receive `[m][4]` entries.
    #[allow(clippy::too_many_arguments)] // mirrors the kernel's bindings
    pub fn router(
        &mut self,
        h: &Buf,
        weights: &Buf,
        bias: &Buf,
        m: usize,
        e: usize,
        ids: &Buf,
        expert_weights: &Buf,
    ) -> Result<(), GpuError> {
        if m == 0
            || m > 65535
            || h.len < m * e
            || weights.len < ROUTER_EXPERTS * e
            || bias.len < ROUTER_EXPERTS
            || ids.len < m * ROUTER_USED
            || expert_weights.len < m * ROUTER_USED
        {
            return Err(GpuError::Shape(format!("router of {m} x {e}")));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.router,
            &Quad {
                a: m as u32,
                b: e as u32,
                c: 0,
                d: 0,
            },
            &[
                &h.buffer,
                &weights.buffer,
                &bias.buffer,
                &ids.buffer,
                &expert_weights.buffer,
            ],
            (m as u32, 1, 1),
        );
        Ok(())
    }

    /// A product over the expert weights `w` (`experts * n` rows) for the compact rows of `plan`: compact row
    /// `i` of `out` (`[entries][n]`) is the activation row `plan.rowmap[i]` of `a` when `gather` is set,
    /// else row `i` of `a`, times the rows of its expert; plus the expert's slice of `bias` when given.
    pub fn moe_matmul(
        &mut self,
        w: &GpuMatrix,
        a: &GpuActivations,
        plan: &MoePlan,
        gather: bool,
        bias: Option<&Buf>,
        out: &Buf,
    ) -> Result<(), GpuError> {
        if w.kind != WeightKind::Mxfp4 {
            return Err(GpuError::Shape(
                "grouped products are built for MXFP4 experts".into(),
            ));
        }
        if w.blocks != a.blocks || !w.rows.is_multiple_of(plan.experts) {
            return Err(GpuError::Shape(format!(
                "{} weight rows for {} experts, {} vs {} blocks",
                w.rows, plan.experts, w.blocks, a.blocks
            )));
        }
        let n = w.rows / plan.experts;
        if (!gather && a.m < plan.entries)
            || out.len < plan.entries * n
            || bias.is_some_and(|b| b.len < w.rows)
        {
            return Err(GpuError::Shape(format!(
                "grouped product of {} entries x {n}",
                plan.entries
            )));
        }
        if plan.entries == 0 {
            return Ok(());
        }
        let dims = Dims {
            m: plan.entries as u32,
            n: n as u32,
            nb: w.blocks as u32,
            flags: u32::from(bias.is_some()) | (u32::from(gather) << 2),
        };
        let dims_buf = self.uniform(&dims);
        let bias_buffer = bias.map_or(&self.gpu.no_bias, |b| &b.buffer);
        let groups = (
            n.div_ceil(8 * self.gpu.moe_tile.1 as usize) as u32,
            plan.tile_count as u32,
            1,
        );
        let gpu = self.gpu;
        self.dispatch(
            &gpu.gemm_moe,
            &[
                entry(0, &dims_buf),
                entry(1, &w.quants),
                entry(2, &w.scales),
                entry(3, &a.quants),
                entry(4, &a.scales),
                entry(5, &out.buffer),
                entry(6, bias_buffer),
                entry(7, &plan.tiles.buffer),
                entry(8, &plan.rowmap.buffer),
            ],
            groups,
        );
        Ok(())
    }

    /// Add each token's weighted expert outputs (`down`, compact `[entries][e]`) to its residual row of `x`,
    /// in slot order.
    pub fn moe_combine(
        &mut self,
        down: &Buf,
        plan: &MoePlan,
        expert_weights: &Buf,
        x: &Buf,
        e: usize,
    ) -> Result<(), GpuError> {
        let m = plan.tokens;
        if down.len < plan.entries * e || expert_weights.len < m * plan.used || x.len < m * e {
            return Err(GpuError::Shape(format!("moe combine of {m} x {e}")));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.moe_combine,
            &Quad {
                a: m as u32,
                b: e as u32,
                c: plan.used as u32,
                d: 0,
            },
            &[
                &down.buffer,
                &plan.entry_of.buffer,
                &expert_weights.buffer,
                &x.buffer,
            ],
            groups_1d(m * e, 256),
        );
        Ok(())
    }

    /// Launch a kernel whose bindings are one uniform block followed by storage buffers 1, 2, ...
    fn run_simple<T: bytemuck::Pod>(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        params: &T,
        buffers: &[&wgpu::Buffer],
        groups: (u32, u32, u32),
    ) {
        let uniform = self.uniform(params);
        let mut entries = vec![entry(0, &uniform)];
        entries.extend(
            buffers
                .iter()
                .enumerate()
                .map(|(i, b)| entry(i as u32 + 1, b)),
        );
        self.dispatch(pipeline, &entries, groups);
    }

    /// Rotate `m` tokens' `heads` heads of `hd` floats each in place with the per-token `(cos, sin)` table
    /// `rot` (`[m][hd / 2][2]`).
    pub fn rope(
        &mut self,
        x: &Buf,
        rot: &Buf,
        m: usize,
        heads: usize,
        hd: usize,
    ) -> Result<(), GpuError> {
        if hd == 0 || !hd.is_multiple_of(2) || x.len < m * heads * hd || rot.len < m * hd {
            return Err(GpuError::Shape(format!("rope of {m} x {heads} x {hd}")));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.rope,
            &Quad {
                a: m as u32,
                b: heads as u32,
                c: hd as u32,
                d: 0,
            },
            &[&x.buffer, &rot.buffer],
            groups_1d(m * heads * hd / 2, 256),
        );
        Ok(())
    }

    /// Store `m` rows of `kw` floats as half precision into `cache` at positions `pos0..`.
    pub fn kv_store(
        &mut self,
        src: &Buf,
        cache: &Buf,
        m: usize,
        kw: usize,
        pos0: usize,
    ) -> Result<(), GpuError> {
        if kw == 0 || !kw.is_multiple_of(2) || src.len < m * kw || cache.len < (pos0 + m) * kw / 2 {
            return Err(GpuError::Shape(format!(
                "kv store of {m} x {kw} at position {pos0}"
            )));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.kv_store,
            &Quad {
                a: m as u32,
                b: kw as u32,
                c: pos0 as u32,
                d: 0,
            },
            &[&src.buffer, &cache.buffer],
            groups_1d(m * kw / 2, 256),
        );
        Ok(())
    }

    /// Causal sliding or full attention with sinks for `shape.m` tokens; head dimension 64, 8 query heads
    /// per KV head. `queries` and `out` are `[m][q_width]`; the caches hold `[position][kv_width]` halves
    /// (two per word) and must already contain the keys and values of positions up to `pos0 + m - 1`;
    /// `sinks` has one logit per query head.
    pub fn attention(
        &mut self,
        shape: AttentionShape,
        queries: &Buf,
        keys: &Buf,
        values: &Buf,
        sinks: &Buf,
        out: &Buf,
    ) -> Result<(), GpuError> {
        let AttentionShape {
            m,
            pos0,
            window,
            kv_width,
            q_width,
            scale,
        } = shape;
        let (kv_heads, heads) = (kv_width / 64, q_width / 64);
        let positions = pos0 + m;
        if kv_width == 0
            || !kv_width.is_multiple_of(64)
            || q_width != kv_heads * 8 * 64
            || queries.len < m * q_width
            || out.len < m * q_width
            || keys.len < positions * kv_width / 2
            || values.len < positions * kv_width / 2
            || sinks.len < heads
            || m == 0
            || m > 65535
        {
            return Err(GpuError::Shape(format!("attention shape {shape:?}")));
        }
        let gpu = self.gpu;
        self.run_simple(
            &gpu.attention,
            &AttentionParams {
                m: m as u32,
                pos0: pos0 as u32,
                window: window as u32,
                kw: kv_width as u32,
                qw: q_width as u32,
                scale,
                pad: [0; 2],
            },
            &[
                &queries.buffer,
                &keys.buffer,
                &values.buffer,
                &sinks.buffer,
                &out.buffer,
            ],
            (kv_heads as u32, m as u32, 1),
        );
        Ok(())
    }

    /// Submit everything recorded and wait for it to finish.
    pub fn submit(self) -> Result<(), GpuError> {
        self.gpu.queue.submit([self.encoder.finish()]);
        self.gpu
            .device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| GpuError::Readback(e.to_string()))?;
        Ok(())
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

    /// The straightforward definitions, to check the threaded repackers against on inputs large enough to be
    /// split (ragged sizes included).
    #[test]
    fn threaded_repacking_equals_the_plain_definition() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        };
        for n in [20_000usize, 40_001, 65_536 + 3] {
            let q8: Vec<u8> = (0..n * Q8_0_BYTES).map(|_| next()).collect();
            let (quants, scales) = repack_q8_0(&q8);
            let mut want_q = Vec::new();
            let mut halves = Vec::new();
            for b in q8.as_chunks::<Q8_0_BYTES>().0 {
                halves.push(u16::from_le_bytes([b[0], b[1]]));
                want_q.extend(le_words(&b[2..]));
            }
            let want_s: Vec<u32> = halves
                .chunks(2)
                .map(|p| u32::from(p[0]) | (u32::from(*p.get(1).unwrap_or(&0)) << 16))
                .collect();
            assert!(quants == want_q && scales == want_s, "q8_0, {n} blocks");

            let mx: Vec<u8> = (0..n * MXFP4_BYTES).map(|_| next()).collect();
            let (nibbles, exponents) = repack_mxfp4(&mx);
            let mut want_n = Vec::new();
            let mut want_e = Vec::new();
            for b in mx.as_chunks::<MXFP4_BYTES>().0 {
                want_e.push(b[0]);
                want_n.extend(le_words(&b[1..]));
            }
            assert!(
                nibbles == want_n && exponents == le_words(&want_e),
                "mxfp4, {n} blocks"
            );
        }
    }

    #[test]
    fn empty_inputs_repack_to_nothing() {
        assert!(repack_q8_0(&[]).0.is_empty());
        assert!(repack_mxfp4(&[0u8; 16]).0.is_empty());
    }
}
