//! Host model of the KAR CUDA kernels: the decode argument guard, bit-literal models of the decode, multiply and
//! SwiGLU kernels (MultiplyDims is the multiply launch shape), and the reference stager that fills a packet.

use super::{
    BLOCK_THREADS, BOOK_REGION_BYTES, DecodeParams, MAX_COLUMNS, MAX_LEVEL, MAX_RANGE_ELEMENTS, MAX_SWIGLU_VALUES,
    MAX_TOKENS, MIN_LEVEL, NAN_BITS, Result, STATUS_BAD_ARGUMENT, STATUS_NONFINITE_INPUT, STATUS_NONFINITE_OUTPUT,
    WindowPlan, f16_to_f32, le16, le32, nonfinite_f16, reject,
};

/// The argument guard at the top of `leleka_kar_decode_levels_f32`. It runs in
/// 64-bit arithmetic before any packet byte is read, so a corrupt parameter
/// block cannot cause an out-of-bounds device read.
pub fn decode_params_valid(p: &DecodeParams) -> bool {
    level_and_count_ok(p) && group_ok(p) && layout_ok(p) && regions_fit(p)
}

fn level_and_count_ok(p: &DecodeParams) -> bool {
    let level = u64::from(p.level);
    let count = u64::from(p.count);
    (u64::from(MIN_LEVEL)..=u64::from(MAX_LEVEL)).contains(&level)
        && level <= u64::from(p.staged_planes)
        && count != 0
        && count <= MAX_RANGE_ELEMENTS
}

fn group_ok(p: &DecodeParams) -> bool {
    let group = u64::from(p.group);
    group != 0 && group <= 1024 && group.is_multiple_of(32) && p.head32 < 32 && u64::from(p.head_group) < group
}

fn layout_ok(p: &DecodeParams) -> bool {
    p.scales_offset.is_multiple_of(2)
        && p.planes_offset.is_multiple_of(4)
        && p.plane_stride_words.is_multiple_of(4)
        && p.window_words <= p.plane_stride_words
        && u64::from(p.packet_bytes) >= BOOK_REGION_BYTES
}

/// Every staged word / group the loop can touch exists, and every region
/// lies inside the packet. Only called once the level, count and group are valid.
fn regions_fit(p: &DecodeParams) -> bool {
    let level = u64::from(p.level);
    let count = u64::from(p.count);
    let group = u64::from(p.group);
    let words_needed = (u64::from(p.head32) + count).div_ceil(32);
    let groups_needed = (u64::from(p.head_group) + count - 1) / group + 1;
    words_needed <= u64::from(p.window_words)
        && groups_needed <= u64::from(p.window_groups)
        && u64::from(p.scales_offset) + 2 * u64::from(p.window_groups) <= u64::from(p.packet_bytes)
        && u64::from(p.planes_offset) + level * u64::from(p.plane_stride_words) * 4 <= u64::from(p.packet_bytes)
}

/// `gridDim.x` for a decode of `count` elements.
pub fn decode_grid(count: u32) -> u32 {
    count.div_ceil(BLOCK_THREADS)
}

/// Literal model of `leleka_kar_decode_levels_f32`: block loop, shared book
/// load plus barrier, then one thread per output element. Returns the status
/// word. On `STATUS_BAD_ARGUMENT` no output element is written.
pub fn kernel_decode(p: &DecodeParams, packet: &[u8], out: &mut [f32]) -> u32 {
    let mut status = 0u32;
    if !decode_params_valid(p) || packet.len() < p.packet_bytes as usize || out.len() < p.count as usize {
        return STATUS_BAD_ARGUMENT;
    }
    for block in 0..decode_grid(p.count) {
        let (book, book_status) = load_book(p, packet);
        status |= book_status;
        // ---- barrier ----
        status |= decode_block(p, packet, &book, block, out);
    }
    status
}

/// Shared-memory book as f32, loaded by the first 2^L threads, then
/// __syncthreads(). Any non-finite table entry flags the launch.
fn load_book(p: &DecodeParams, packet: &[u8]) -> ([f32; 32], u32) {
    let mut book = [0f32; 32];
    let mut status = 0u32;
    for thread in 0..BLOCK_THREADS {
        if thread < (1 << p.level) {
            let bits = le16(packet, 2 * thread as usize);
            if nonfinite_f16(bits) {
                status |= STATUS_NONFINITE_INPUT;
            }
            book[thread as usize] = f16_to_f32(bits);
        }
    }
    (book, status)
}

/// One thread per output element of the block.
fn decode_block(p: &DecodeParams, packet: &[u8], book: &[f32; 32], block: u32, out: &mut [f32]) -> u32 {
    let mut status = 0u32;
    for thread in 0..BLOCK_THREADS {
        let i = block * BLOCK_THREADS + thread;
        if i >= p.count {
            continue;
        }
        status |= decode_element(p, packet, book, i, out);
    }
    status
}

fn decode_element(p: &DecodeParams, packet: &[u8], book: &[f32; 32], i: u32, out: &mut [f32]) -> u32 {
    let position = p.head32 + i;
    let word = position / 32;
    let bit = position % 32;
    let group_index = (p.head_group + i) / p.group;
    let mut code = 0u32;
    for plane in 0..p.level {
        let at = p.planes_offset as usize + (plane as usize * p.plane_stride_words as usize + word as usize) * 4;
        code = (code << 1) | ((le32(packet, at) >> bit) & 1);
    }
    let scale_bits = le16(packet, p.scales_offset as usize + 2 * group_index as usize);
    if nonfinite_f16(scale_bits) {
        out[i as usize] = f32::from_bits(NAN_BITS);
        return STATUS_NONFINITE_INPUT;
    }
    // Single binary32 multiply (device: __fmul_rn), as in kar_codec.
    out[i as usize] = book[code as usize] * f16_to_f32(scale_bits);
    0
}

/// The launch shape of `leleka_kar_multiply_f32`: `columns` per row, `rows` of the weight matrix, `tokens` of input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiplyDims {
    pub columns: u32,
    pub rows: u32,
    pub tokens: u32,
}

impl MultiplyDims {
    pub const fn new(columns: u32, rows: u32, tokens: u32) -> Self {
        Self { columns, rows, tokens }
    }
}

/// Literal model of `leleka_kar_multiply_f32`: one block per (row, token),
/// 256 lanes striding the columns with separately rounded multiply/add, then
/// the fixed 128..1 shared-memory tree. Output is `[token][row]`.
pub fn kernel_multiply(weights: &[f32], input: &[f32], dims: MultiplyDims, out: &mut [f32]) -> u32 {
    let MultiplyDims { columns, rows, tokens } = dims;
    let (cols, nrows) = (columns as usize, rows as usize);
    if !multiply_args_ok(weights, input, (columns, rows, tokens), out.len()) {
        return STATUS_BAD_ARGUMENT;
    }
    let mut status = 0u32;
    for token in 0..tokens as usize {
        for row in 0..nrows {
            let total = row_total(&weights[row * cols..(row + 1) * cols], &input[token * cols..(token + 1) * cols]);
            if !total.is_finite() {
                status |= STATUS_NONFINITE_OUTPUT;
            }
            out[token * nrows + row] = total;
        }
    }
    status
}

fn multiply_args_ok(weights: &[f32], input: &[f32], (columns, rows, tokens): (u32, u32, u32), out_len: usize) -> bool {
    let (cols, nrows) = (columns as usize, rows as usize);
    columns != 0
        && rows != 0
        && tokens != 0
        && tokens <= MAX_TOKENS
        && u64::from(columns) <= MAX_COLUMNS
        && u64::from(columns) * u64::from(rows) <= MAX_RANGE_ELEMENTS
        && weights.len() >= cols * nrows
        && input.len() >= cols * tokens as usize
        && out_len >= nrows * tokens as usize
}

/// One block: 256 lanes striding the columns, then the fixed 128..1 tree.
fn row_total(weights: &[f32], input: &[f32]) -> f32 {
    let mut partial = [0f32; BLOCK_THREADS as usize];
    lane_sums(weights, input, &mut partial);
    let mut stride = (BLOCK_THREADS / 2) as usize;
    while stride > 0 {
        for lane in 0..stride {
            partial[lane] += partial[lane + stride];
        }
        stride >>= 1;
    }
    partial[0]
}

#[allow(clippy::needless_range_loop)] // lane indices mirror threadIdx.x
fn lane_sums(weights: &[f32], input: &[f32], partial: &mut [f32; BLOCK_THREADS as usize]) {
    for lane in 0..BLOCK_THREADS as usize {
        let mut sum = 0f32;
        let mut column = lane;
        while column < weights.len() {
            sum += weights[column] * input[column];
            column += BLOCK_THREADS as usize;
        }
        partial[lane] = sum;
    }
}

/// Model of `leleka_kar_swiglu_f32`: `silu(gate) * up` in binary32. The device
/// uses `expf`, which is not guaranteed to match Rust's `exp` bit for bit; the
/// GPU smoke compares this stage with a tolerance, never as a bit claim.
pub fn kernel_swiglu(gate: &[f32], up: &[f32], act: &mut [f32]) -> u32 {
    let values = gate.len();
    if values == 0 || values as u64 > MAX_SWIGLU_VALUES || up.len() != values || act.len() < values {
        return STATUS_BAD_ARGUMENT;
    }
    let mut status = 0;
    for ((out, g), u) in act.iter_mut().zip(gate).zip(up) {
        let result = (g / (1.0 + (-g).exp())) * u;
        if !result.is_finite() {
            status |= STATUS_NONFINITE_OUTPUT;
        }
        *out = result;
    }
    status
}

/// Copy the planned ranges out of an in-memory archive image into a zeroed
/// packet. Production stages from a verified mapping through the same
/// `WindowPlan::ranges`; this is the reference stager.
pub fn stage_packet(plan: &WindowPlan, archive: &[u8]) -> Result<Vec<u8>> {
    let mut packet = vec![0u8; plan.packet_bytes() as usize];
    for range in plan.ranges() {
        let (Some(source_end), Some(packet_end)) =
            (range.archive_offset.checked_add(range.len), range.packet_offset.checked_add(range.len))
        else {
            return reject("KAR stage range overflows");
        };
        if source_end > archive.len() as u64 || packet_end > packet.len() as u64 {
            return reject("KAR stage range is outside the archive or packet");
        }
        packet[range.packet_offset as usize..packet_end as usize]
            .copy_from_slice(&archive[range.archive_offset as usize..source_end as usize]);
    }
    Ok(packet)
}
