//! Moved out of the parent module by STRA-338: impl NativeParity.

#[allow(unused_imports)]
use super::*;

impl<'ctx> NativeParity<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>) -> BenchResult<Self> {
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
    pub(super) fn idle(&self) -> BenchResult<()> {
        self.state.healthy()?;
        if self.state.active.get() {
            Err("Original parity expert still owned".into())
        } else {
            Ok(())
        }
    }
    pub(super) fn expert(&self, e: &NativeParityExpert<'ctx>) -> BenchResult<()> {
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
