//! Operands of `OriginalMtpPrefill::record` (STRA-338): the call, the admission and staging results, and the block.

#[allow(unused_imports)]
use super::*;

/// Host copies of the four runs of one 4-cell page.
pub(in super::super) type PageRuns = [Vec<u8>; 4];

/// Byte extents of the ten weights, in the order of `weight_refs`: embedding norm and fc, hidden norm and fc, GR norm,
/// down and up, key, value and key norm.
pub(in super::super) const WEIGHT_EXTENTS: [usize; 10] = [
    10240,
    2560 * 80 * 34,
    40960,
    2560 * 80 * 34,
    40960,
    320 * 10240 * 2,
    10240 * 320 * 2,
    512 * 80 * 34,
    512 * 80 * 34,
    1024,
];

/// What the caller of `record` supplies besides the buffers: the prior snapshot, the tokens, the cells, the policy,
/// and the weights and embedding table.
#[derive(Clone, Copy)]
pub(in super::super) struct Call<'a> {
    pub(in super::super) prior: &'a MtpInt8Snapshot,
    pub(in super::super) tokens: &'a [i32],
    pub(in super::super) cell0: usize,
    pub(in super::super) first_needed: usize,
    pub(in super::super) policy: &'a DraftKvPolicy,
    pub(in super::super) weights: &'a OriginalMtpPrefillWeights<'a, 'a>,
    pub(in super::super) embedding: &'a OriginalMtpEmbedding<'a, 'a>,
}

/// The workspace and ring one `record` walk mutates, with its cancellation poll.
pub(in super::super) struct RecordRun<'a, 'ctx, C> {
    pub(in super::super) workspace: &'a mut NativeBatchWorkspace<'ctx>,
    pub(in super::super) ring: &'a mut MtpOriginalInt8<'ctx>,
    pub(in super::super) cancelled: &'a mut C,
}

/// A block and the addresses of its computed K and V.
pub(in super::super) struct AppendBlock<'a> {
    pub(in super::super) blk: &'a Block<'a>,
    pub(in super::super) kv: (u64, u64),
}

/// A kernel of the program: its asset (module) and entry index.
#[derive(Clone, Copy)]
pub(in super::super) struct KernelAt {
    pub(in super::super) asset: usize,
    pub(in super::super) index: usize,
}
impl KernelAt {
    /// The kernel `index` of module `asset`.
    pub(in super::super) const fn new(asset: usize, index: usize) -> Self {
        Self { asset, index }
    }
}

/// The launch shape of a kernel: grid, block and dynamic shared memory.
#[derive(Clone, Copy)]
pub(in super::super) struct KernelShape {
    pub(in super::super) grid: [u32; 3],
    pub(in super::super) block: [u32; 3],
    pub(in super::super) shared: u32,
}

/// The device addresses of one projection: the activation, the weight and the output.
#[derive(Clone, Copy)]
pub(in super::super) struct ProjectionAddresses {
    pub(in super::super) x: u64,
    pub(in super::super) w: u64,
    pub(in super::super) y: u64,
}

/// The shape of one projection: its rows and output width, the expert-bound slot and the finite-status stage.
#[derive(Clone, Copy)]
pub(in super::super) struct ProjectionDims {
    pub(in super::super) rows: usize,
    pub(in super::super) out: usize,
    pub(in super::super) bound_slot: usize,
    pub(in super::super) stage: usize,
}

/// The outcome of the checks that precede any device work: run from row `r0`, or finish with an outcome.
pub(in super::super) enum Admit {
    Run(usize),
    Done(DraftKvOutcome),
}

/// The staged operands, or the outcome that ends the call before the first block.
pub(in super::super) enum Stage {
    Ready(Staged),
    Done(DraftKvOutcome),
}

/// The prompt region and the device operands every block reads.
pub(in super::super) struct Staged {
    pub(in super::super) r: Region,
    pub(in super::super) r0: usize,
    pub(in super::super) wh: [BufferHandle; 10],
    pub(in super::super) eh: BufferHandle,
    pub(in super::super) rh: BufferHandle,
    pub(in super::super) rbytes: usize,
    pub(in super::super) table_bytes: usize,
}

/// One block of `nb` tokens from token `b0`, whose first cell is `c0`.
pub(in super::super) struct Block<'a> {
    pub(in super::super) st: &'a Staged,
    pub(in super::super) nb: usize,
    pub(in super::super) b0: usize,
    pub(in super::super) c0: usize,
}

/// The GR scratch addresses of a block.
pub(in super::super) struct GrBufs {
    pub(in super::super) rm: u64,
    pub(in super::super) gated: u64,
    pub(in super::super) xn: u64,
    pub(in super::super) lo: u64,
    pub(in super::super) lo16: u64,
    pub(in super::super) grs: u64,
    pub(in super::super) mixed: u64,
    pub(in super::super) mixedh: u64,
}

impl GrBufs {
    pub(in super::super) fn new(r: &Region, nb: usize) -> Result<Self> {
        Ok(Self {
            rm: r.address(5, nb * 40960)?,
            gated: r.address(6, nb * 40960)?,
            xn: r.address(8, nb * 20480)?,
            lo: r.address(9, nb * 1280)?,
            lo16: r.address(10, nb * 640)?,
            grs: r.address(11, nb * 16)?,
            mixed: r.address(12, nb * 10240)?,
            mixedh: r.address(13, nb * 5120)?,
        })
    }
}

impl Staged {
    /// The serve ring is built from prepared spans of the drafter's shared region, so buffers 0..5 are not separately
    /// owned DeviceBuffers; compare by address (ring.address works for both layouts).
    pub(in super::super) fn check_ring(
        &self,
        ring: &MtpOriginalInt8<'_>,
        region: BufferHandle,
        region_bytes: usize,
    ) -> Result<()> {
        for i in 0..5 {
            let hv = ring.address(i)?;
            let n = ring.sizes[i];
            let ov = |o: u64, on: usize| hv < o.saturating_add(on as u64) && o < hv.saturating_add(n as u64);
            if ov(region.qwen_address(), region_bytes)
                || ov(self.rh.qwen_address(), self.rbytes)
                || self.wh.iter().zip(WEIGHT_EXTENTS).any(|(w, n2)| ov(w.qwen_address(), n2))
                || ov(self.eh.qwen_address(), self.table_bytes)
            {
                return Err(Error::OutputAliasesInput);
            }
        }
        Ok(())
    }
}
