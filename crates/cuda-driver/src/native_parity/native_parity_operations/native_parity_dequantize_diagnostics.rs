//! Diagnostic operations of the native parity harness: per-role expert dequantisation, gate embedding, the Q5_1 and
//! BF16 embedding checks, and expert release. They exist to compare device output with the Original, not to serve.

use super::{
    Arg, BenchResult, Command, DeviceBuffer, FF, H, NativeParity, NativeParityExpert, Rc, Temporary, address,
    bytes_f32, bytes_i32, command, first, floats, message, read,
};

fn check_gate_rows(rows: &[i32], e: &NativeParityExpert<'_>) -> BenchResult<()> {
    if rows.len() != FF || rows.iter().enumerate().any(|(i, &r)| r != (FF - 1 - i) as i32) || e.enqueued.get() {
        return Err("Original gate embedding token extent/order".into());
    }
    Ok(())
}
fn gate_embed_command(e: &NativeParityExpert<'_>, diag: &[DeviceBuffer<'_>]) -> BenchResult<Command> {
    command(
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
    )
}
impl<'ctx> NativeParity<'ctx> {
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
        let cmds = dequant_commands(e, role, &diag)?;
        self.state.enqueue(cmds)?;
        self.state.drain()?;
        self.read_dequantized(&diag)
    }
    fn read_dequantized(&self, diag: &[DeviceBuffer<'ctx>]) -> BenchResult<(Vec<f32>, Vec<u16>)> {
        let f = floats(read(&self.state, &diag[0], H * FF * 4)?)?;
        let raw = read(&self.state, &diag[1], H * FF * 2)?;
        let mut h = Vec::new();
        h.try_reserve_exact(H * FF).map_err(|_| "half readback allocation")?;
        for v in raw.as_chunks::<2>().0.iter() {
            h.push(u16::from_le_bytes([v[0], v[1]]));
        }
        Ok((f, h))
    }
    pub fn embed_expert_gate(&mut self, e: &NativeParityExpert<'ctx>, rows: &[i32]) -> BenchResult<Vec<f32>> {
        self.expert(e)?;
        check_gate_rows(rows, e)?;
        e.diagnostics()?;
        let diag = e.diagnostic.borrow();
        self.state.enqueue(vec![gate_embed_command(e, &diag)?])?;
        self.state.drain()?;
        floats(read(&self.state, &diag[0], H * FF * 4)?)
    }
    pub fn release_expert(&mut self, e: NativeParityExpert<'ctx>) -> BenchResult<()> {
        if !Rc::ptr_eq(&self.state, &e.state) {
            return Err("foreign Original expert release".into());
        }
        e.release()
    }
    pub fn q5_one_min(&mut self, weights: &[u8], input: &[f32]) -> BenchResult<(Vec<f32>, Vec<u8>)> {
        self.idle()?;
        if weights.len() != 64 * 20 * 24 || input.len() != 640 {
            return Err("Original Q5_1 extent".into());
        }
        let mut owned = Temporary::new(self.state.clone())?;
        let result = self.q5_run(&mut owned, weights, input);
        first(result, owned.release())
    }
    fn q5_run(&self, owned: &mut Temporary<'ctx>, weights: &[u8], input: &[f32]) -> BenchResult<(Vec<f32>, Vec<u8>)> {
        for n in [weights.len(), 640 * 4, 720, 64 * 4] {
            owned.buffers.push(message(self.state.context.allocate(n))?);
        }
        let b = &owned.buffers;
        self.state.upload(&b[0], weights)?;
        self.state.upload(&b[1], &bytes_f32(input)?)?;
        self.state.enqueue(q5_commands(b, weights.len())?)?;
        self.state.drain()?;
        self.q5_download(b)
    }
    fn q5_download(&self, b: &[DeviceBuffer<'ctx>]) -> BenchResult<(Vec<f32>, Vec<u8>)> {
        Ok((floats(read(&self.state, &b[3], 256)?)?, read(&self.state, &b[2], 720)?))
    }
    pub fn bf16_embedding(&mut self, table: &[u16], ids: &[i32]) -> BenchResult<(Vec<f32>, Vec<f32>)> {
        self.idle()?;
        if table.len() != 61 * H || ids.len() != 97 || ids.iter().any(|&i| !(0..61).contains(&i)) {
            return Err("Original BF16 embedding extent".into());
        }
        let mut owned = Temporary::new(self.state.clone())?;
        let result = self.bf16_run(&mut owned, table, ids);
        first(result, owned.release())
    }
    fn bf16_run(&self, owned: &mut Temporary<'ctx>, table: &[u16], ids: &[i32]) -> BenchResult<(Vec<f32>, Vec<f32>)> {
        self.bf16_stage(owned, table, ids)?;
        let b = &owned.buffers;
        let gather = self.bf16_gather(b)?;
        self.state.enqueue(vec![bf16_dequant_command(b)?])?;
        self.state.drain()?;
        Ok((gather, floats(read(&self.state, &b[2], 61 * H * 4)?)?))
    }
    fn bf16_stage(&self, owned: &mut Temporary<'ctx>, table: &[u16], ids: &[i32]) -> BenchResult<()> {
        for n in [61 * H * 2, 97 * 4, 97 * H * 4] {
            owned.buffers.push(message(self.state.context.allocate(n))?);
        }
        let b = &owned.buffers;
        let mut raw = Vec::new();
        raw.try_reserve_exact(table.len() * 2).map_err(|_| "BF16 staging allocation")?;
        for h in table {
            raw.extend_from_slice(&h.to_le_bytes());
        }
        self.state.upload(&b[0], &raw)?;
        self.state.upload(&b[1], &bytes_i32(ids)?)
    }
    fn bf16_gather(&self, b: &[DeviceBuffer<'ctx>]) -> BenchResult<Vec<f32>> {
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
        floats(read(&self.state, &b[2], 97 * H * 4)?)
    }
    pub fn close(self) -> BenchResult<()> {
        if Rc::strong_count(&self.state) != 1 {
            return Err("Original parity expert still owned at close".into());
        }
        let mut s = Rc::try_unwrap(self.state).map_err(|_| "parity owner shared")?;
        s.close()
    }
}

/// Dequantises one role (gate, up or down) of the expert to f32 and f16 diagnostics.
fn dequant_commands(e: &NativeParityExpert<'_>, role: usize, diag: &[DeviceBuffer<'_>]) -> BenchResult<Vec<Command>> {
    let (ty, off, nbytes) = match role {
        0 => (e.layout.gu, 0, e.layout.up as usize),
        1 => (e.layout.gu, e.layout.up as usize, e.layout.up as usize),
        _ => (e.layout.down, e.layout.d as usize, e.layout.bytes as usize - e.layout.d as usize),
    };
    let a = address(&e.buffers[0], off, nbytes)?;
    Ok(vec![
        command(
            "parity_dequant_f32",
            [6400, 1, 1],
            [32, 1, 1],
            vec![Arg::I32(ty), Arg::Address(a), Arg::Address(address(&diag[0], 0, H * FF * 4)?)],
        )?,
        command(
            "parity_dequant_f16",
            [6400, 1, 1],
            [32, 1, 1],
            vec![Arg::I32(ty), Arg::Address(a), Arg::Address(address(&diag[1], 0, H * FF * 2)?)],
        )?,
    ])
}

fn q5_commands(b: &[DeviceBuffer<'_>], weight_bytes: usize) -> BenchResult<Vec<Command>> {
    Ok(vec![
        command(
            "parity_quant",
            [3, 1, 1],
            [256, 1, 1],
            vec![Arg::Address(address(&b[1], 0, 2560)?), Arg::Address(address(&b[2], 0, 720)?), Arg::I64(640)],
        )?,
        command(
            "parity_mmvq_7",
            [16, 1, 1],
            [32, 4, 1],
            vec![
                Arg::Address(address(&b[0], 0, weight_bytes)?),
                Arg::U64(480),
                Arg::Address(address(&b[2], 0, 720)?),
                Arg::Address(address(&b[3], 0, 256)?),
                Arg::I32(640),
                Arg::I32(64),
                Arg::I32(1),
            ],
        )?,
    ])
}

fn bf16_dequant_command(b: &[DeviceBuffer<'_>]) -> BenchResult<Command> {
    command(
        "parity_dequant_f32",
        [610, 1, 1],
        [32, 1, 1],
        vec![Arg::I32(30), Arg::Address(address(&b[0], 0, 61 * H * 2)?), Arg::Address(address(&b[2], 0, 61 * H * 4)?)],
    )
}
