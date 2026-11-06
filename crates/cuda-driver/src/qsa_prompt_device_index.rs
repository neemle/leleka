//! Private real-arena continuation of the exact old prompt program.
use super::run_phases::{HostStaging, run_theta, step_bytes};
use super::*;
impl<'ctx> QsaPromptIndexWorkspace<'ctx> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_original_arena(
        &mut self,
        p0: u32,
        t: u32,
        pooled: &[f32],
        tail: &[f32],
        dead: &[f32],
        raw_h: ffi::BufferHandle,
        qfull_h: ffi::BufferHandle,
        iq_h: ffi::BufferHandle,
        gamma: [ffi::BufferHandle; 4],
        out: [ffi::BufferHandle; 5],
        ws: &mut NativeBatchWorkspace<'ctx>,
        decode: bool,
    ) -> Result<()> {
        let n = t as usize;
        let p = p0 as usize;
        self.upload_run_state(p, pooled, tail, dead)?;
        let steps = step_bytes(p, n)?;
        let status = self.handle(10, 64)?;
        let mut commands: Vec<(Launch, Arguments)> = Vec::new();
        commands.try_reserve_exact(32 + 4 * n.div_ceil(256)).map_err(|_| Error::HostAllocation)?;
        let theta = run_theta()?;
        let (decode_positions, positions) = if decode {
            let (words, span) = self.decode_position_words(p0, n)?;
            (words, Some(span))
        } else {
            (Vec::new(), None)
        };
        let plan = self.arena_plan((t, p0, decode), (raw_h, iq_h, out[0]), status, (positions, theta))?;
        self.push_run_commands(&mut commands, &plan, Some(qfull_h), gamma, out)?;
        let mut host =
            HostStaging { commands, steps, zero: vec![0u8; 64], flags: vec![0u8; 64], kv: None, decode_positions };
        self.execute_run(&plan, out, ws, &mut host)?;
        self.check_run_flags(&host.flags)?;
        self.check_selected_ids(out[3], p, n)
    }
    pub(super) fn final_state_original_arena(
        &mut self,
        p0: usize,
        t: usize,
        initial_tail: &[f32],
        raw_h: ffi::BufferHandle,
    ) -> Result<QsaPromptIndexState> {
        let end = p0 + t;
        let sizes = [(end / 4 + 1) * 128 * 4, 384 * 4, 128 * 4];
        let mut values: Vec<Box<[f32]>> = Vec::new();
        values.try_reserve_exact(3).map_err(|_| Error::HostAllocation)?;
        for (i, size) in sizes.into_iter().enumerate() {
            let bytes = self.read(self.handle(i, size)?, size)?;
            let mut v = Vec::new();
            v.try_reserve_exact(size / 4).map_err(|_| Error::HostAllocation)?;
            v.extend(bytes.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
            if v.iter().any(|x| !x.is_finite()) {
                return Err(Error::NonFiniteMmqOutput("QSA final index"));
            }
            values.push(v.into_boxed_slice());
        }
        let bytes = self.read(raw_h, t * 128 * 4)?;
        let mut rounded = Vec::new();
        rounded.try_reserve_exact(t * 128).map_err(|_| Error::HostAllocation)?;
        rounded.extend(bytes.as_chunks::<4>().0.iter().map(|x| f32::from_le_bytes(*x)));
        if rounded.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFiniteMmqOutput("QSA rounded index rows"));
        }
        let mut old_tail = [0.0; 384];
        old_tail.copy_from_slice(initial_tail);
        Ok(QsaPromptIndexState {
            end: end as u32,
            p0: p0 as u32,
            t: t as u32,
            initial_tail: old_tail,
            rounded: rounded.into_boxed_slice(),
            pooled: values.remove(0),
            tail: values.remove(0),
            dead: values.remove(0),
        })
    }
}
