//! Shared fixtures of the KV-stream GPU proofs: an xorshift Rng, device upload / address / byte helpers, a kernel
//! launch and module-load wrapper, random value groups and block selections, and the expected pool image layout.

use super::{
    Arg, Arguments, Context, DeviceBuffer, HD, Module, NativeBatchWorkspace, PAGE, Result, Rng, combine, kv_q8,
};

impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(super) fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

pub(super) fn upload<'ctx>(c: &'ctx Context<'ctx>, bytes: &[u8]) -> Result<DeviceBuffer<'ctx>> {
    let mut b = c.allocate(bytes.len())?;
    if let Err(e) = b.copy_from(bytes) {
        return combine(Err(e), b.release());
    }
    Ok(b)
}
pub(super) fn addr(b: &DeviceBuffer<'_>) -> u64 {
    b.handle.expect("live buffer").qwen_address()
}
pub(super) fn f32s(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub(super) fn i32s(xs: &[i32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
/// One kernel of a module: its entry index and its grid and block shape.
#[derive(Clone, Copy)]
pub(super) struct KernelShape {
    pub(super) index: usize,
    pub(super) grid: [u32; 3],
    pub(super) block: u32,
}
pub(super) fn launch(
    c: &Context<'_>,
    m: &Module,
    w: &mut NativeBatchWorkspace<'_>,
    shape: KernelShape,
    args: Vec<Arg>,
) -> Result<()> {
    let KernelShape { index, grid, block } = shape;
    let mut a = Arguments::new(args)?;
    let g = c.enter()?;
    let op = m.launch(
        index,
        crate::qsa_prompt_attention_ffi::LaunchGeometry::new(grid, block, 0),
        w.blas()?.stream(),
        &mut a,
    );
    let sync = w.blas()?.synchronize();
    combine(combine(op, sync), g.finish())
}
pub(super) fn load(c: &Context<'_>, ptx: &'static [u8], entries: &'static [&'static std::ffi::CStr]) -> Result<Module> {
    let g = c.enter()?;
    let m = Module::load(ptx, entries);
    let pop = g.finish();
    let m = m?;
    pop?;
    Ok(m)
}

/// One 64-value group with a property the encoder must get exactly right.
pub(super) fn group(rng: &mut Rng, kind: usize) -> [f32; 64] {
    let mut x = [0.0f32; 64];
    match kind % 7 {
        0 => {} // all zero: scale 0, codes 0
        1 => {
            // scale fp16(127/127) = 1: ties at .5 round to even
            for (i, v) in x.iter_mut().enumerate() {
                *v = (i as f32 - 32.0) + 0.5;
            }
            x[0] = 127.0;
        }
        2 => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 4e-4), // subnormal fp16 scale
        3 => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 6.0e4), // near the fp16 range
        4 => {
            x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 3.0);
            x[17] = -9.75; // a single negative extreme gives code -127
        }
        5 => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * 1e-6), // scale rounds to fp16 zero: codes 0
        _ => x.iter_mut().for_each(|v| *v = (rng.unit() - 0.5) * (0.01 + 40.0 * rng.unit())),
    }
    x
}

/// The page layout the expected images are built over: the resident `table`, the page counts of the identity and
/// the slot image and the `sentinel` byte everything else holds.
#[derive(Clone, Copy)]
pub(super) struct ImageLayout<'a> {
    pub(super) table: &'a [i32],
    pub(super) identity_pages: usize,
    pub(super) resident_pages: usize,
    pub(super) sentinel: u8,
}

/// Expected images after appending rows `pos0..pos0 + t` of `k`/`v` (`[t][2 heads][256]`): identity layout
/// (host copy and stage) and slot layout through `table` (resident pool). `sentinel` everywhere else.
pub(super) fn expected(
    k: &[f32],
    v: &[f32],
    (pos0, t): (usize, usize),
    layout: ImageLayout<'_>,
) -> ([Vec<u8>; 4], [Vec<u8>; 4]) {
    let ImageLayout { table, identity_pages, resident_pages, sentinel } = layout;
    let mut ident = PAGE.map(|n| vec![sentinel; n * identity_pages]);
    let mut slots = PAGE.map(|n| vec![sentinel; n * resident_pages]);
    for r in 0..t {
        let pos = pos0 + r;
        for h in 0..2 {
            for (side, x) in [(0usize, k), (1, v)] {
                let (codes, scales) = kv_q8::quantize_head(&x[(r * 2 + h) * HD..(r * 2 + h + 1) * HD]);
                place_head(&mut ident, (side, h, pos), pos / 4, (&codes, &scales));
                if table[pos / 4] >= 0 {
                    place_head(&mut slots, (side, h, pos), table[pos / 4] as usize, (&codes, &scales));
                }
            }
        }
    }
    (ident, slots)
}

/// Write one head's codes and scales of position `pos` into `page` of `image` (`side` 0 = K, 1 = V).
fn place_head(
    image: &mut [Vec<u8>; 4],
    (side, h, pos): (usize, usize, usize),
    page: usize,
    (codes, scales): (&[i8], &[u16]),
) {
    let row = (page * 2 + h) * 4 + pos % 4;
    for (d, c) in codes.iter().enumerate() {
        image[side][row * HD + d] = *c as u8;
    }
    for (g, s) in scales.iter().enumerate() {
        image[2 + side][(row * 4 + g) * 2..(row * 4 + g) * 2 + 2].copy_from_slice(&s.to_le_bytes());
    }
}

/// One query's selection: `blocks` distinct ascending blocks expanded to cells, the last block possibly partial.
pub(super) fn selection(rng: &mut Rng, n_blocks: usize, near: usize) -> Vec<i32> {
    let mut blocks = std::collections::BTreeSet::new();
    // the recent window (as the indexer's tail) plus top-k blocks spread over the whole context
    for b in near.saturating_sub(64)..near {
        blocks.insert(b);
    }
    while blocks.len() < 512 {
        blocks.insert(rng.below(n_blocks));
    }
    let mut ids: Vec<i32> = blocks.iter().flat_map(|&b| (0..4).map(move |i| (b * 4 + i) as i32)).collect();
    ids.truncate(2048 - rng.below(3));
    ids
}
