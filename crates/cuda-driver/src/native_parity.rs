//! Literal Original native_expert_parity CUDA owner. Offline benchmark only.
use crate::native_parity_ffi::{Api, Arg, Command, Layout};
use crate::{Context, DeviceBuffer, Error, Result};
use std::{
    cell::{Cell, RefCell},
    ffi::CString,
    rc::Rc,
};
type BenchResult<T> = std::result::Result<T, String>;
const H: usize = 2560;
const FF: usize = 640;
const NT: usize = 3;
// Root seals the compiled literal asset and replaces None with the pinned bytes.
// An unsealed source asset cannot produce a real CUDA completion.
const SEALED_PTX_PIN: Option<(usize, [u8; 32])> = None;
fn sealed_ptx() -> Option<&'static [u8]> {
    crate::sealed_ptx::pinned(concat!(include_str!("native_parity.ptx"), "\0").as_bytes(), SEALED_PTX_PIN)
}
fn message<T>(r: Result<T>) -> BenchResult<T> {
    r.map_err(|e| e.to_string())
}
fn first<T>(primary: BenchResult<T>, secondary: BenchResult<()>) -> BenchResult<T> {
    match (primary, secondary) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(e),
        (Ok(v), Ok(())) => Ok(v),
    }
}
pub fn native_parity_iq_supported(t: i32) -> bool {
    matches!(
        t,
        16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42 | 11 | 12 | 13 | 7 | 8
    )
}
pub fn native_parity_embed_supported(t: i32) -> bool {
    native_parity_iq_supported(t) || t == 30
}
pub fn native_parity_row_bytes(t: i32, n: usize) -> usize {
    match t {
        16 => n / 256 * 66,
        17 => n / 256 * 74,
        18 => n / 256 * 98,
        20 => n / 32 * 18,
        21 => n / 256 * 110,
        22 => n / 256 * 82,
        29 => n / 256 * 56,
        23 => n / 256 * 136,
        11 => n / 256 * 110,
        42 => n / 64 * 18,
        12 => n / 256 * 144,
        13 => n / 256 * 176,
        7 => n / 32 * 24,
        8 => n / 32 * 34,
        30 => n * 2,
        _ => 0,
    }
}
fn split(t: i32) -> bool {
    matches!(t, 16 | 17 | 18 | 20 | 21 | 22 | 23 | 29 | 42)
}
fn layout(gu: i32, down: i32) -> BenchResult<Layout> {
    if !matches!(gu, 16 | 17 | 18 | 21 | 22 | 23 | 29 | 42 | 12 | 13 | 8)
        || !matches!(down, 20 | 23 | 42 | 7 | 8)
    {
        return Err("Original grouped format unsupported".into());
    }
    let g = native_parity_row_bytes(gu, H);
    let d = native_parity_row_bytes(down, FF);
    let up = FF * g;
    let off = up * 2;
    Ok(Layout {
        gu,
        down,
        h: H as i64,
        ff: FF as i64,
        gu_row: g as u64,
        down_row: d as u64,
        up: up as u64,
        d: off as u64,
        bytes: (off + H * d) as u64,
    })
}
fn command(
    name: &'static str,
    grid: [u32; 3],
    block: [u32; 3],
    args: Vec<Arg>,
) -> BenchResult<Command> {
    message(Command::new(name, grid, block, args))
}
fn address(b: &DeviceBuffer<'_>, offset: usize, bytes: usize) -> BenchResult<u64> {
    let h = b
        .handle
        .ok_or_else(|| "parity buffer released".to_string())?;
    message(h.checked_subspan(b.len(), offset, bytes)).map(|h| h.qwen_address())
}
fn bytes_f32(v: &[f32]) -> BenchResult<Vec<u8>> {
    let n = v.len().checked_mul(4).ok_or("input extent overflow")?;
    let mut b = Vec::new();
    b.try_reserve_exact(n).map_err(|_| "input allocation")?;
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    Ok(b)
}
fn bytes_i32(v: &[i32]) -> BenchResult<Vec<u8>> {
    let mut b = Vec::new();
    b.try_reserve_exact(v.len() * 4)
        .map_err(|_| "token allocation")?;
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    Ok(b)
}
fn floats(v: Vec<u8>) -> BenchResult<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(v.len() / 4)
        .map_err(|_| "F32 readback allocation")?;
    for x in v.chunks_exact(4) {
        out.push(f32::from_le_bytes(
            x.try_into().map_err(|_| "F32 readback extent")?,
        ));
    }
    Ok(out)
}
struct State<'ctx> {
    context: &'ctx Context<'ctx>,
    api: Option<Api>,
    stream: Cell<Option<usize>>,
    module: Cell<Option<usize>>,
    pending: Cell<bool>,
    failed: Cell<bool>,
    active: Cell<bool>,
    commands: RefCell<Vec<Command>>,
    staging: RefCell<Vec<Vec<u8>>>,
    entries: Vec<(&'static str, usize)>,
}
impl State<'_> {
    fn healthy(&self) -> BenchResult<()> {
        if self.failed.get() || self.context.is_poisoned() {
            Err("Original parity owner failed".into())
        } else {
            Ok(())
        }
    }
    fn upload(&self, b: &DeviceBuffer<'_>, payload: &[u8]) -> BenchResult<()> {
        self.healthy()?;
        if !std::ptr::eq(b.context, self.context) || payload.len() != b.len() {
            return Err("Original upload whole extent/Context".into());
        }
        let handle = b.handle.ok_or("Original upload released")?;
        let mut staging = Vec::new();
        staging
            .try_reserve_exact(payload.len())
            .map_err(|_| "Original upload staging")?;
        staging.extend_from_slice(payload);
        self.staging
            .borrow_mut()
            .try_reserve_exact(1)
            .map_err(|_| "Original staging directory")?;
        let guard = message(self.context.enter())?;
        self.pending.set(true);
        let copy = message(self.context.driver.api.copy_from(handle, &staging));
        self.staging.borrow_mut().push(staging);
        let pop = message(guard.finish());
        if pop.is_err() {
            self.uncertain();
            return first(copy, pop);
        }
        if copy.is_err() {
            self.failed.set(true);
            return first(copy, self.drain());
        }
        Ok(())
    }
    fn enqueue(&self, mut commands: Vec<Command>) -> BenchResult<()> {
        self.healthy()?;
        let api = self.api.as_ref().ok_or("parity ABI closed")?;
        let stream = self.stream.get().ok_or("parity stream closed")?;
        // Reserve every retained argument before the first queued instruction.
        self.commands
            .borrow_mut()
            .try_reserve_exact(commands.len())
            .map_err(|_| "parity command allocation")?;
        for c in &commands {
            if !self.entries.iter().any(|(n, _)| *n == c.name) {
                return Err("unregistered parity kernel".into());
            }
        }
        let guard = message(self.context.enter())?;
        let mut launch = Ok(());
        self.pending.set(true);
        for c in &mut commands {
            let f = self
                .entries
                .iter()
                .find(|(n, _)| *n == c.name)
                .ok_or("parity entry")?
                .1;
            if let Err(e) = message(api.launch(f, stream, c)) {
                launch = Err(e);
                break;
            }
        }
        self.commands.borrow_mut().extend(commands);
        let pop = message(guard.finish());
        if pop.is_err() {
            self.uncertain();
            return first(launch, pop);
        }
        if launch.is_err() {
            self.failed.set(true);
            return first(launch, self.drain());
        }
        Ok(())
    }
    fn uncertain(&self) {
        self.failed.set(true);
        self.context.poison();
        self.context.retain_driver();
    }
    fn drain(&self) -> BenchResult<()> {
        if !self.pending.get() {
            return Ok(());
        }
        let guard = match message(self.context.enter()) {
            Ok(g) => g,
            Err(e) => {
                self.uncertain();
                return Err(e);
            }
        };
        let sync = message(
            self.api
                .as_ref()
                .ok_or("parity ABI closed")?
                .sync(self.stream.get().ok_or("parity stream closed")?),
        );
        let pop = message(guard.finish());
        if sync.is_err() || pop.is_err() {
            self.uncertain();
            return first(sync, pop);
        }
        self.pending.set(false);
        self.commands.borrow_mut().clear();
        self.staging.borrow_mut().clear();
        Ok(())
    }
    fn close(&mut self) -> BenchResult<()> {
        let drain = self.drain();
        if self.context.is_poisoned() || self.pending.get() {
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
            std::mem::forget(std::mem::take(self.commands.get_mut()));
            std::mem::forget(std::mem::take(self.staging.get_mut()));
            self.context.retain_driver();
            return first(
                drain,
                Err("Original parity completion/context uncertain".into()),
            );
        }
        let guard = message(self.context.enter())?;
        let api = self.api.as_ref().ok_or("parity ABI closed")?;
        let unload = self
            .module
            .take()
            .map_or(Ok(()), |m| message(api.unload(m)));
        let destroy = self
            .stream
            .take()
            .map_or(Ok(()), |s| message(api.destroy(s)));
        let pop = message(guard.finish());
        if unload.is_err() || destroy.is_err() || pop.is_err() {
            self.uncertain();
            if let Some(api) = self.api.take() {
                std::mem::forget(api);
            }
        }
        first(first(first(drain, unload), destroy), pop)
    }
}
impl Drop for State<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub struct NativeParity<'ctx> {
    state: Rc<State<'ctx>>,
    old: bool,
}
pub struct NativeParityExpert<'ctx> {
    state: Rc<State<'ctx>>,
    layout: Layout,
    buffers: Vec<DeviceBuffer<'ctx>>,
    diagnostic: RefCell<Vec<DeviceBuffer<'ctx>>>,
    enqueued: Cell<bool>,
}
impl<'ctx> Context<'ctx> {
    pub fn native_parity(&'ctx self) -> BenchResult<NativeParity<'ctx>> {
        NativeParity::new(self)
    }
}
impl<'ctx> NativeParity<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> BenchResult<Self> {
        let ptx = sealed_ptx().ok_or("Original parity asset is unsealed")?;
        let guard = message(context.enter())?;
        let api = message(Api::load())?;
        let stream = match message(api.create()) {
            Ok(s) => s,
            Err(e) => return first(Err(e), message(guard.finish())),
        };
        let module = match message(api.module(ptx)) {
            Ok(m) => m,
            Err(e) => {
                let cleanup = message(api.destroy(stream));
                return first(first(Err(e), cleanup), message(guard.finish()));
            }
        };
        let mut state = State {
            context,
            api: Some(api),
            stream: Cell::new(Some(stream)),
            module: Cell::new(Some(module)),
            pending: Cell::new(false),
            failed: Cell::new(false),
            active: Cell::new(false),
            commands: RefCell::new(Vec::new()),
            staging: RefCell::new(Vec::new()),
            entries: Vec::new(),
        };
        let admit = (|| {
            state
                .entries
                .try_reserve_exact(ENTRIES.len())
                .map_err(|_| "parity function allocation")?;
            for &name in ENTRIES {
                let c = CString::new(name).map_err(|_| "parity entry NUL")?;
                state.entries.push((
                    name,
                    message(state.api.as_ref().ok_or("parity ABI")?.function(module, &c))?,
                ));
            }
            Ok(())
        })();
        let pop = message(guard.finish());
        if pop.is_err() {
            state.uncertain();
        }
        first(admit, pop)?;
        let old = std::env::var_os("STRATA_OLD_IQ_MMVQ").is_some_and(|x| {
            #[cfg(unix)]
            use std::os::unix::ffi::OsStrExt;
            #[cfg(unix)]
            let b = x.as_bytes();
            #[cfg(not(unix))]
            let b = x.as_encoded_bytes();
            !b.is_empty() && b[0] != b'0'
        });
        Ok(Self {
            state: Rc::new(state),
            old,
        })
    }
    fn idle(&self) -> BenchResult<()> {
        self.state.healthy()?;
        if self.state.active.get() {
            Err("Original parity expert still owned".into())
        } else {
            Ok(())
        }
    }
    fn expert(&self, e: &NativeParityExpert<'ctx>) -> BenchResult<()> {
        self.state.healthy()?;
        if !Rc::ptr_eq(&self.state, &e.state) || e.buffers.len() != 10 {
            Err("foreign Original parity expert".into())
        } else {
            Ok(())
        }
    }
    pub fn old_kernels(&self) -> bool {
        self.old
    }
    pub fn set_old_kernels(&mut self, old: bool) {
        self.old = old;
    }
    pub fn prepare_expert(
        &mut self,
        gu: i32,
        down: i32,
        blob: &[u8],
        input: &[f32],
    ) -> BenchResult<NativeParityExpert<'ctx>> {
        self.idle()?;
        let l = layout(gu, down)?;
        if blob.len() != l.bytes as usize || input.len() != NT * H {
            return Err("Original parity expert extent".into());
        }
        let mut e = NativeParityExpert {
            state: self.state.clone(),
            layout: l,
            buffers: Vec::new(),
            diagnostic: RefCell::new(Vec::new()),
            enqueued: Cell::new(false),
        };
        self.state.active.set(true);
        let prepare = (|| {
            e.buffers
                .try_reserve_exact(10)
                .map_err(|_| "parity expert directory")?;
            for n in [
                blob.len(),
                NT * H * 4,
                NT * (H / 32) * 36,
                25344,
                NT * H * 4,
                8,
                8,
                4,
                NT * 4,
                NT * 4,
            ] {
                e.buffers.push(message(self.state.context.allocate(n))?);
            }
            self.state.upload(&e.buffers[0], blob)?;
            self.state.upload(&e.buffers[1], &bytes_f32(input)?)?;
            self.state.upload(
                &e.buffers[5],
                &address(&e.buffers[0], 0, blob.len())?.to_le_bytes(),
            )?;
            self.state
                .upload(&e.buffers[6], &bytes_i32(&[0, NT as i32])?)?;
            self.state.upload(&e.buffers[7], &1i32.to_le_bytes())?;
            self.state.upload(&e.buffers[8], &bytes_i32(&[0, 1, 2])?)?;
            self.state.upload(&e.buffers[9], &bytes_i32(&[0, 1, 2])?)?;
            self.state.enqueue(vec![command(
                "parity_quant",
                [30, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::Address(address(&e.buffers[1], 0, NT * H * 4)?),
                    Arg::Address(address(&e.buffers[2], 0, NT * (H / 32) * 36)?),
                    Arg::I64((NT * H) as i64),
                ],
            )?])
        })();
        if let Err(err) = prepare {
            return first(Err(err), e.release());
        }
        Ok(e)
    }
    pub fn enqueue_expert(&mut self, e: &mut NativeParityExpert<'ctx>) -> BenchResult<()> {
        self.expert(e)?;
        if e.enqueued.get() {
            return Err("download required before another Original expert launch".into());
        }
        let b = &e.buffers;
        let l = e.layout;
        let gate = address(&b[3], 0, 7680)?;
        let up = address(&b[3], 7680, 7680)?;
        let hidden = address(&b[3], 15360, 7680)?;
        let hq = address(&b[3], 23040, 2160)?;
        let gu = gu_entry(l.gu, !self.old && split(l.gu))?;
        let down = down_entry(l.down, !self.old && split(l.down))?;
        let args = || -> BenchResult<Vec<Arg>> {
            Ok(vec![
                Arg::Address(address(&b[5], 0, 8)?),
                Arg::Address(address(&b[6], 0, 8)?),
                Arg::Address(address(&b[7], 0, 4)?),
            ])
        };
        let mut g = args()?;
        g.extend([
            Arg::Address(address(&b[9], 0, 12)?),
            Arg::Address(address(&b[2], 0, 8640)?),
            Arg::Layout(l),
            Arg::Address(gate),
            Arg::Address(up),
        ]);
        let mut d = args()?;
        d.extend([
            Arg::Address(address(&b[8], 0, 12)?),
            Arg::Address(hq),
            Arg::Layout(l),
            Arg::Address(address(&b[4], 0, NT * H * 4)?),
        ]);
        let cmds = vec![
            command(gu, [160, 1, 1], [256, 1, 1], g)?,
            command(
                "parity_swiglu",
                [8, 1, 1],
                [256, 1, 1],
                vec![
                    Arg::Address(gate),
                    Arg::Address(up),
                    Arg::Address(hidden),
                    Arg::I64(1920),
                ],
            )?,
            command(
                "parity_quant",
                [8, 1, 1],
                [256, 1, 1],
                vec![Arg::Address(hidden), Arg::Address(hq), Arg::I64(1920)],
            )?,
            command(down, [320, 1, 1], [256, 1, 1], d)?,
        ];
        self.state.enqueue(cmds)?;
        e.enqueued.set(true);
        Ok(())
    }
    pub fn download_expert(&mut self, e: &mut NativeParityExpert<'ctx>) -> BenchResult<Vec<f32>> {
        self.expert(e)?;
        if !e.enqueued.get() {
            return Err("Original expert was not enqueued".into());
        }
        self.state.drain()?;
        let v = floats(read(&self.state, &e.buffers[4], NT * H * 4)?)?;
        e.enqueued.set(false);
        Ok(v)
    }
    pub fn dequantize_expert_role(
        &mut self,
        e: &NativeParityExpert<'ctx>,
        role: usize,
    ) -> BenchResult<(Vec<f32>, Vec<u16>)> {
        self.expert(e)?;
        if role >= 3 || e.enqueued.get() {
            return Err("Original dequant role or pending expert".into());
        }
        e.diagnostics()?;
        let diag = e.diagnostic.borrow();
        let (ty, off, nbytes) = match role {
            0 => (e.layout.gu, 0, e.layout.up as usize),
            1 => (e.layout.gu, e.layout.up as usize, e.layout.up as usize),
            _ => (
                e.layout.down,
                e.layout.d as usize,
                e.layout.bytes as usize - e.layout.d as usize,
            ),
        };
        let a = address(&e.buffers[0], off, nbytes)?;
        self.state.enqueue(vec![
            command(
                "parity_dequant_f32",
                [6400, 1, 1],
                [32, 1, 1],
                vec![
                    Arg::I32(ty),
                    Arg::Address(a),
                    Arg::Address(address(&diag[0], 0, H * FF * 4)?),
                ],
            )?,
            command(
                "parity_dequant_f16",
                [6400, 1, 1],
                [32, 1, 1],
                vec![
                    Arg::I32(ty),
                    Arg::Address(a),
                    Arg::Address(address(&diag[1], 0, H * FF * 2)?),
                ],
            )?,
        ])?;
        self.state.drain()?;
        let f = floats(read(&self.state, &diag[0], H * FF * 4)?)?;
        let raw = read(&self.state, &diag[1], H * FF * 2)?;
        let mut h = Vec::new();
        h.try_reserve_exact(H * FF)
            .map_err(|_| "half readback allocation")?;
        for v in raw.chunks_exact(2) {
            h.push(u16::from_le_bytes([v[0], v[1]]));
        }
        Ok((f, h))
    }
    pub fn embed_expert_gate(
        &mut self,
        e: &NativeParityExpert<'ctx>,
        rows: &[i32],
    ) -> BenchResult<Vec<f32>> {
        self.expert(e)?;
        if rows.len() != FF
            || rows
                .iter()
                .enumerate()
                .any(|(i, &r)| r != (FF - 1 - i) as i32)
            || e.enqueued.get()
        {
            return Err("Original gate embedding token extent/order".into());
        }
        e.diagnostics()?;
        let diag = e.diagnostic.borrow();
        self.state.enqueue(vec![command(
            "parity_embed",
            [10, FF as u32, 1],
            [32, 1, 1],
            vec![
                Arg::I32(e.layout.gu),
                Arg::Address(address(&e.buffers[0], 0, e.layout.up as usize)?),
                Arg::U64(e.layout.gu_row),
                Arg::Address(address(&diag[2], 0, FF * 4)?),
                Arg::I64(H as i64),
                Arg::Address(address(&diag[0], 0, H * FF * 4)?),
            ],
        )?])?;
        self.state.drain()?;
        floats(read(&self.state, &diag[0], H * FF * 4)?)
    }
    pub fn release_expert(&mut self, e: NativeParityExpert<'ctx>) -> BenchResult<()> {
        if !Rc::ptr_eq(&self.state, &e.state) {
            return Err("foreign Original expert release".into());
        }
        e.release()
    }
    pub fn q5_one_min(
        &mut self,
        weights: &[u8],
        input: &[f32],
    ) -> BenchResult<(Vec<f32>, Vec<u8>)> {
        self.idle()?;
        if weights.len() != 64 * 20 * 24 || input.len() != 640 {
            return Err("Original Q5_1 extent".into());
        }
        let mut owned = Temporary::new(self.state.clone())?;
        let result = (|| {
            for n in [weights.len(), 640 * 4, 720, 64 * 4] {
                owned.buffers.push(message(self.state.context.allocate(n))?);
            }
            let b = &owned.buffers;
            self.state.upload(&b[0], weights)?;
            self.state.upload(&b[1], &bytes_f32(input)?)?;
            self.state.enqueue(vec![
                command(
                    "parity_quant",
                    [3, 1, 1],
                    [256, 1, 1],
                    vec![
                        Arg::Address(address(&b[1], 0, 2560)?),
                        Arg::Address(address(&b[2], 0, 720)?),
                        Arg::I64(640),
                    ],
                )?,
                command(
                    "parity_mmvq_7",
                    [16, 1, 1],
                    [32, 4, 1],
                    vec![
                        Arg::Address(address(&b[0], 0, weights.len())?),
                        Arg::U64(480),
                        Arg::Address(address(&b[2], 0, 720)?),
                        Arg::Address(address(&b[3], 0, 256)?),
                        Arg::I32(640),
                        Arg::I32(64),
                        Arg::I32(1),
                    ],
                )?,
            ])?;
            self.state.drain()?;
            Ok((
                floats(read(&self.state, &b[3], 256)?)?,
                read(&self.state, &b[2], 720)?,
            ))
        })();
        first(result, owned.release())
    }
    pub fn bf16_embedding(
        &mut self,
        table: &[u16],
        ids: &[i32],
    ) -> BenchResult<(Vec<f32>, Vec<f32>)> {
        self.idle()?;
        if table.len() != 61 * H || ids.len() != 97 || ids.iter().any(|&i| !(0..61).contains(&i)) {
            return Err("Original BF16 embedding extent".into());
        }
        let mut owned = Temporary::new(self.state.clone())?;
        let result = (|| {
            for n in [61 * H * 2, 97 * 4, 97 * H * 4] {
                owned.buffers.push(message(self.state.context.allocate(n))?);
            }
            let b = &owned.buffers;
            let mut raw = Vec::new();
            raw.try_reserve_exact(table.len() * 2)
                .map_err(|_| "BF16 staging allocation")?;
            for h in table {
                raw.extend_from_slice(&h.to_le_bytes());
            }
            self.state.upload(&b[0], &raw)?;
            self.state.upload(&b[1], &bytes_i32(ids)?)?;
            self.state.enqueue(vec![command(
                "parity_embed",
                [10, 97, 1],
                [32, 1, 1],
                vec![
                    Arg::I32(30),
                    Arg::Address(address(&b[0], 0, 61 * H * 2)?),
                    Arg::U64((H * 2) as u64),
                    Arg::Address(address(&b[1], 0, 97 * 4)?),
                    Arg::I64(H as i64),
                    Arg::Address(address(&b[2], 0, 97 * H * 4)?),
                ],
            )?])?;
            self.state.drain()?;
            let gather = floats(read(&self.state, &b[2], 97 * H * 4)?)?;
            self.state.enqueue(vec![command(
                "parity_dequant_f32",
                [610, 1, 1],
                [32, 1, 1],
                vec![
                    Arg::I32(30),
                    Arg::Address(address(&b[0], 0, 61 * H * 2)?),
                    Arg::Address(address(&b[2], 0, 61 * H * 4)?),
                ],
            )?])?;
            self.state.drain()?;
            Ok((gather, floats(read(&self.state, &b[2], 61 * H * 4)?)?))
        })();
        first(result, owned.release())
    }
    pub fn close(self) -> BenchResult<()> {
        if Rc::strong_count(&self.state) != 1 {
            return Err("Original parity expert still owned at close".into());
        }
        let mut s = Rc::try_unwrap(self.state).map_err(|_| "parity owner shared")?;
        s.close()
    }
}
impl<'ctx> NativeParityExpert<'ctx> {
    fn diagnostics(&self) -> BenchResult<()> {
        let mut d = self.diagnostic.borrow_mut();
        if !d.is_empty() {
            return if d.len() == 3 {
                Ok(())
            } else {
                Err("partial diagnostic owners".into())
            };
        }
        d.try_reserve_exact(3).map_err(|_| "diagnostic directory")?;
        for n in [H * FF * 4, H * FF * 2, FF * 4] {
            d.push(message(self.state.context.allocate(n))?);
        }
        {
            let mut reverse = Vec::new();
            reverse
                .try_reserve_exact(FF)
                .map_err(|_| "reverse token allocation")?;
            for r in 0..FF {
                reverse.push((FF - 1 - r) as i32);
            }
            self.state.upload(&d[2], &bytes_i32(&reverse)?)
        }
    }
    fn release(mut self) -> BenchResult<()> {
        self.release_inner()
    }
    fn release_inner(&mut self) -> BenchResult<()> {
        let mut r = self.state.drain();
        for b in self.diagnostic.get_mut().drain(..) {
            r = first(r, message(b.release()));
        }
        for b in self.buffers.drain(..) {
            r = first(r, message(b.release()));
        }
        self.state.active.set(false);
        r
    }
}
impl Drop for NativeParityExpert<'_> {
    fn drop(&mut self) {
        let _ = self.release_inner();
    }
}
struct Temporary<'ctx> {
    state: Rc<State<'ctx>>,
    buffers: Vec<DeviceBuffer<'ctx>>,
}
impl<'ctx> Temporary<'ctx> {
    fn new(state: Rc<State<'ctx>>) -> BenchResult<Self> {
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(4)
            .map_err(|_| "temporary owner directory")?;
        Ok(Self { state, buffers })
    }
    fn release(mut self) -> BenchResult<()> {
        self.release_inner()
    }
    fn release_inner(&mut self) -> BenchResult<()> {
        let mut r = self.state.drain();
        for b in self.buffers.drain(..) {
            r = first(r, message(b.release()));
        }
        r
    }
}
impl Drop for Temporary<'_> {
    fn drop(&mut self) {
        let _ = self.release_inner();
    }
}
fn read(state: &State<'_>, b: &DeviceBuffer<'_>, bytes: usize) -> BenchResult<Vec<u8>> {
    let whole = message(b.handle.ok_or(Error::ContextPoisoned))?;
    let handle = message(whole.checked_subspan(b.len(), 0, bytes))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(bytes)
        .map_err(|_| "readback allocation")?;
    output.resize(bytes, 0);
    let guard = message(b.context.enter())?;
    let copy = message(b.context.driver.api.copy_to(handle, &mut output));
    // The same blocking DtoH copy as cudaMemcpy in the Original benchmark.
    // On a failed copy, drain before host/destination owners can be reclaimed.
    let sync = if copy.is_err() {
        message(b.context.driver.api.synchronize())
    } else {
        Ok(())
    };
    let pop = message(guard.finish());
    if copy.is_err() {
        state.failed.set(true);
    }
    if sync.is_err() || pop.is_err() {
        state.failed.set(true);
        b.context.poison();
        b.context.retain_driver();
        std::mem::forget(output);
        return first(first(copy, sync), pop).map(|()| Vec::new());
    }
    copy?;
    Ok(output)
}

const ENTRIES: &[&str] = &[
    "parity_gu_16_mono",
    "parity_gu_16_multi",
    "parity_gu_17_mono",
    "parity_gu_17_multi",
    "parity_gu_18_mono",
    "parity_gu_18_multi",
    "parity_gu_21_mono",
    "parity_gu_21_multi",
    "parity_gu_22_mono",
    "parity_gu_22_multi",
    "parity_gu_23_mono",
    "parity_gu_23_multi",
    "parity_gu_29_mono",
    "parity_gu_29_multi",
    "parity_gu_42_mono",
    "parity_gu_42_multi",
    "parity_gu_12_mono",
    "parity_gu_13_mono",
    "parity_gu_8_mono",
    "parity_down_20_mono",
    "parity_down_20_multi",
    "parity_down_23_mono",
    "parity_down_23_multi",
    "parity_down_42_mono",
    "parity_down_42_multi",
    "parity_down_7_mono",
    "parity_down_8_mono",
    "parity_quant",
    "parity_swiglu",
    "parity_mmvq_7",
    "parity_dequant_f32",
    "parity_dequant_f16",
    "parity_embed",
];
fn gu_entry(kind: i32, multi: bool) -> BenchResult<&'static str> {
    match (kind, multi) {
        (16, false) => Ok("parity_gu_16_mono"),
        (16, true) => Ok("parity_gu_16_multi"),
        (17, false) => Ok("parity_gu_17_mono"),
        (17, true) => Ok("parity_gu_17_multi"),
        (18, false) => Ok("parity_gu_18_mono"),
        (18, true) => Ok("parity_gu_18_multi"),
        (21, false) => Ok("parity_gu_21_mono"),
        (21, true) => Ok("parity_gu_21_multi"),
        (22, false) => Ok("parity_gu_22_mono"),
        (22, true) => Ok("parity_gu_22_multi"),
        (23, false) => Ok("parity_gu_23_mono"),
        (23, true) => Ok("parity_gu_23_multi"),
        (29, false) => Ok("parity_gu_29_mono"),
        (29, true) => Ok("parity_gu_29_multi"),
        (42, false) => Ok("parity_gu_42_mono"),
        (42, true) => Ok("parity_gu_42_multi"),
        (12, false) => Ok("parity_gu_12_mono"),
        (13, false) => Ok("parity_gu_13_mono"),
        (8, false) => Ok("parity_gu_8_mono"),
        _ => Err("Original kernel format/split dispatch".into()),
    }
}
fn down_entry(kind: i32, multi: bool) -> BenchResult<&'static str> {
    match (kind, multi) {
        (20, false) => Ok("parity_down_20_mono"),
        (20, true) => Ok("parity_down_20_multi"),
        (23, false) => Ok("parity_down_23_mono"),
        (23, true) => Ok("parity_down_23_multi"),
        (42, false) => Ok("parity_down_42_mono"),
        (42, true) => Ok("parity_down_42_multi"),
        (7, false) => Ok("parity_down_7_mono"),
        (8, false) => Ok("parity_down_8_mono"),
        _ => Err("Original kernel format/split dispatch".into()),
    }
}
