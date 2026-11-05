//! Moved out of the parent module by STRA-338: impl OriginalMtpPrefill (3).

#[allow(unused_imports)]
use super::*;


impl<'ctx> OriginalMtpPrefill<'ctx> {
    pub(in super::super) fn run(
        &mut self,
        rows: &mut OriginalPromptRows<'_, '_, '_>,
        w: &mut NativeBatchWorkspace<'ctx>,
        mut cmds: Vec<Cmd>,
        staging: Vec<(BufferHandle, Vec<u8>)>,
    ) -> Result<()> {
        let mut readback = zero_bytes(FLAG_WORDS * 4)?;
        let zero = zero_bytes(FLAG_WORDS * 4)?;
        let status = self
            .status
            .as_ref()
            .ok_or(Error::ContextPoisoned)?
            .handle
            .ok_or(Error::ContextPoisoned)?;
        status.validate_projection_extent(FLAG_WORDS * 4, 4)?;
        for i in 0..5 {
            self.module(i)?;
        }
        let blas = w.blas()?;
        let g = match self.context.enter() {
            Ok(g) => g,
            Err(e) => {
                self.poison();
                rows.mark_failed();
                w.mark_failed();
                return Err(e);
            }
        };
        let mut operation = self.context.driver.api.copy_from(status, &zero);
        if operation.is_ok() {
            for (dst, bytes) in &staging {
                if let Err(e) = self.context.driver.api.copy_from(*dst, bytes) {
                    operation = Err(e);
                    break;
                }
            }
        }
        if operation.is_ok() {
            operation = self.context.driver.api.synchronize();
        }
        if operation.is_ok() {
            for c in &mut cmds {
                let r = match c {
                    Cmd::Kernel {
                        asset,
                        index,
                        grid,
                        block,
                        shared,
                        args,
                    } => self.modules[*asset]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.launch(*index, *grid, *block, *shared, blas.stream(), args)
                        }),
                    Cmd::Copy { dst, src, bytes } => self.modules[0]
                        .as_ref()
                        .map_or(Err(Error::ContextPoisoned), |m| {
                            m.copy(*dst, *src, *bytes, blas.stream())
                        }),
                    Cmd::Gemm {
                        x,
                        w,
                        y,
                        rows,
                        n,
                        k,
                        alpha,
                        beta,
                    } => blas.gemm_bf16(*x, *w, *y, *rows, *n, *k, alpha, beta),
                };
                if let Err(e) = r {
                    operation = Err(e);
                    break;
                }
            }
        }
        let stream = blas.synchronize();
        if operation.is_ok() && stream.is_ok() {
            operation = self.context.driver.api.copy_to(status, &mut readback);
        }
        let device = self.context.driver.api.synchronize();
        let pop = g.finish();
        if operation.is_err() || stream.is_err() || device.is_err() || pop.is_err() {
            self.poison();
            rows.mark_failed();
            w.mark_failed();
        }
        if stream.is_err() || device.is_err() || pop.is_err() {
            std::mem::forget((cmds, staging, zero, readback));
            self.context.retain_driver();
            return combine(combine(combine(operation, stream), device), pop);
        }
        combine(combine(combine(operation, stream), device), pop)?;
        for word in readback.chunks_exact(4) {
            if u32::from_le_bytes(word.try_into().map_err(|_| Error::InvalidSize)?) > 1 {
                self.poison();
                return Err(Error::InvalidDriverValue("draft prefill status"));
            }
        }
        for (stage, word) in readback.chunks_exact(4).enumerate() {
            if u32::from_le_bytes(word.try_into().map_err(|_| Error::InvalidSize)?) != 0 {
                return Err(Error::NonFiniteMmqOutput(match stage {
                    0 => "MTP embedding",
                    1 => "MTP embedding norm",
                    2 => "MTP FC embedding",
                    3 => "MTP hidden norm",
                    4 => "MTP FC hidden",
                    5 => "MTP broadcast",
                    6 => "MTP GR normalized",
                    7 => "MTP GR down",
                    8 => "MTP GR SiLU",
                    9 => "MTP GR up",
                    10 => "MTP GR mixed",
                    11 => "MTP K",
                    12 => "MTP V",
                    13 => "MTP K norm",
                    14 => "MTP K Rope",
                    _ => "MTP INT8 encoded",
                }));
            }
        }
        Ok(())
    }
}
