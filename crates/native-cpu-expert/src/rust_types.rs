//! Original native CPU storage layouts. All dimensions are admitted before kernels.
use super::{Error, FF, H, MAX_ROWS, Result};
#[repr(C, align(64))]
#[derive(Clone)]
pub(super) struct ActQ {
    pub q: [i8; H],
    pub scale: [f32; 80],
    pub sum: [i32; 80],
    pub hx: [f32; 80],
    pub nchunks: i32,
}
impl Default for ActQ {
    fn default() -> Self {
        Self { q: [0; H], scale: [0.0; 80], sum: [0; 80], hx: [0.0; 80], nchunks: 0 }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Q8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}
impl Default for Q8K {
    fn default() -> Self {
        Self { d: 0.0, qs: [0; 256], bsums: [0; 16] }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Q8Zero {
    pub d: u16,
    pub qs: [i8; 32],
}
impl Default for Q8Zero {
    fn default() -> Self {
        Self { d: 0, qs: [0; 32] }
    }
}
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct NativeHidden {
    pub q: [Q8Zero; FF / 32],
    pub padding: [u8; 344],
}
impl Default for NativeHidden {
    fn default() -> Self {
        Self { q: [Q8Zero::default(); FF / 32], padding: [0; 344] }
    }
}
#[repr(C, align(64))]
pub(super) struct SplitBuf {
    pub ff: [[f32; FF]; MAX_ROWS],
    pub a2: [ActQ; MAX_ROWS],
    pub hq: [NativeHidden; MAX_ROWS],
}
impl Default for SplitBuf {
    fn default() -> Self {
        Self {
            ff: [[0.0; FF]; MAX_ROWS],
            a2: std::array::from_fn(|_| ActQ::default()),
            hq: [NativeHidden::default(); MAX_ROWS],
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct NativeFmt {
    pub gu: i32,
    pub down: i32,
    pub gu_row: usize,
    pub down_row: usize,
    pub up_off: usize,
    pub down_off: usize,
    pub bytes: usize,
}
impl NativeFmt {
    pub fn new(gu: i32, down: i32) -> Result<Self> {
        let (q, b) = match gu {
            16 => (256, 66),
            17 => (256, 74),
            18 => (256, 98),
            21 => (256, 110),
            22 => (256, 82),
            23 => (256, 136),
            42 => (64, 18),
            _ => return Err(Error::Unsupported),
        };
        let (dq, db) = match down {
            20 => (32, 18),
            42 => (64, 18),
            _ => return Err(Error::Unsupported),
        };
        let gu_row = H / q * b;
        let down_row = FF / dq * db;
        let up_off = gu_row * FF;
        let down_off = 2 * up_off;
        Ok(Self { gu, down, gu_row, down_row, up_off, down_off, bytes: down_off + down_row * H })
    }
}
const _: () = assert!(std::mem::size_of::<ActQ>() == 3584);
const _: () = assert!(std::mem::size_of::<Q8K>() == 292);
const _: () = assert!(std::mem::size_of::<Q8Zero>() == 34);

const _: () = assert!(std::mem::size_of::<NativeHidden>() == 1024);
const _: () = assert!(std::mem::size_of::<SplitBuf>() == 57344);
