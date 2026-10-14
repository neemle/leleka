//! Same literal attention on the real selected query/IDs/steps/attn arena.
use super::*;
impl<'ctx> QsaPromptAttention<'ctx>{
    pub(crate) fn attend_original_arena(&mut self,w:&mut NativeBatchWorkspace<'ctx>,stage:&QsaPromptStage<'ctx>,kv:&QsaPromptKv<'ctx>,snapshot:&QsaKvSnapshot,inputs:&crate::qsa_prompt_index::OriginalQsaDeviceSelection<'_, '_, '_, 'ctx>)->Result<()>{
        let t=inputs.rows();
        self.validate()?;
        w.validate_context(self.context)?;
        stage.validate(self.context)?;
        if !(1..=self.capacity).contains(&t) {
            return Err(Error::InvalidQwenShape);
        }
        let(hq,hi,hs,out_h)=inputs.attention_spans(self.context)?;
        let(qh,ih,sh)=(hq.qwen_address(),hi.qwen_address(),hs.qwen_address());
        for (h,n) in [(hq,t*6144*4),(hi,t*2051*4),(hs,t*16),(out_h,t*6144*4)]{
            stage.reject_original_span(h,n)?;w.reject_alias(h,n)?;
            for b in self.output.iter().chain(self.status.iter()){
                if h.overlaps(n,b.handle.ok_or(Error::ContextPoisoned)?,b.len()){return Err(Error::OutputAliasesInput)}
            }
        }
        let (pools, table, end) = stage.completed_addresses(kv, snapshot)?;
        self.status
            .as_mut()
            .ok_or(Error::ContextPoisoned)?
            .copy_from(&[0; 4])?;
        let status = checked(
            self.context,
            self.status.as_ref().ok_or(Error::ContextPoisoned)?,
            4,
        )?;
        let out=out_h.qwen_address();
        // Pre-admission scan and fence are mandatory before selected IDs can address pools.
        let guard = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(t as i32),
            Arg::I32(2051),
            Arg::I32(end as i32),
            Arg::U64(status),
        ])?;
        self.run(w, 0, [64, 1, 1], 256, 0, guard)?;
        let flags = self.flags()?;
        if flags & 2 != 0 {
            return Err(Error::InvalidQwenShape);
        }
        if flags & 1 != 0 {
            return Err(Error::InvalidQ8Activation);
        }
        let args = Arguments::new(vec![
            Arg::U64(qh),
            Arg::U64(pools[0]),
            Arg::U64(pools[1]),
            Arg::U64(pools[2]),
            Arg::U64(pools[3]),
            Arg::U64(table),
            Arg::U64(ih),
            Arg::U64(sh),
            Arg::I32(2),
            Arg::I32(4),
            Arg::F32(1.442_695_0_f32 / 16.0),
            Arg::U64(out),
            Arg::I32(2051),
        ])?;
        self.run(w, 1, [t as u32, 2, 1], 128, 45584, args)?;
        let scan = Arguments::new(vec![
            Arg::U64(out),
            Arg::I32((t * 6144) as i32),
            Arg::U64(status),
        ])?;
        self.run(w, 2, [64, 1, 1], 256, 0, scan)?;
        if self.flags()? != 0 {
            return Err(Error::NonFiniteMmqOutput("qsa-prompt-attention"));
        }
        Ok(())
    }
}
