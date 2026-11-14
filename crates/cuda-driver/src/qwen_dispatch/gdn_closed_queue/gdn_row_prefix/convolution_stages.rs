//! First stages of the GDN row program: step-order and operand-identity checks, the push_stage/push_scan helpers,
//! the QKV, alpha and raw-beta scans, and the convolution plus SiLU (own QKV row or a row of a retained columns owner).

use super::{
    Admission, Arguments, CONV, Command, DeviceBuffer, Error, GdnConvBuffers, GdnQueueStage, GdnRowPrefix, OPS,
    Operation, QKV_BYTES, Result, STATUS_BYTES, Step, admission, column_row_offset, ffi, qwen_ffi, ranges_layout,
};

impl<'lease, 'ctx> GdnRowPrefix<'lease, 'ctx> {
    pub(in super::super) fn ready(&self, step: Step) -> Result<()> {
        if let Some(error) = &self.refusal {
            return Err(error.clone());
        }
        if self.step != step {
            return Err(Error::InvalidQwenShape);
        }
        self.queue.status_handle()?;
        Ok(())
    }
    pub(in super::super) fn latch(&mut self, result: Result<()>) -> Result<()> {
        if let Err(error) = &result {
            self.refusal.get_or_insert_with(|| error.clone());
        }
        result
    }
    pub(in super::super) fn handle_of(&self, buffer: &DeviceBuffer<'_>, bytes: usize) -> Result<ffi::BufferHandle> {
        if !std::ptr::eq(self.queue.context, buffer.context) {
            return Err(Error::ContextMismatch);
        }
        if buffer.bytes != bytes {
            return Err(Error::InvalidQwenShape);
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        handle.validate_projection_extent(bytes, 4)?;
        let status = self.queue.status_handle()?;
        if handle.overlaps(bytes, status, STATUS_BYTES) {
            return Err(Error::OutputAliasesInput);
        }
        Ok(handle)
    }
    /// Require the caller's buffer to be the very allocation a previous stage
    /// of this one program produced or scanned; the order is the data flow.
    pub(in super::super) fn same(&self, expected: Option<ffi::BufferHandle>, buffer: &DeviceBuffer<'_>) -> Result<()> {
        match (expected, buffer.handle) {
            (Some(a), Some(b)) if a == b => Ok(()),
            _ => Err(Error::InvalidQwenShape),
        }
    }
    pub(in super::super) fn push_stage(
        &mut self,
        kernel: usize,
        buffers: &[&'lease DeviceBuffer<'lease>],
        epsilon: f32,
    ) -> Result<()> {
        let operation = OPS[kernel];
        let queue = &*self.queue;
        let (_, layout, handles) = admission(
            queue.context,
            buffers,
            Admission {
                operation,
                layout: Ok(operation.layout()),
                asset: qwen_ffi::asset(operation),
                epsilon,
                in_place: false,
            },
        )?;
        let function = queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.qwen[kernel];
        self.commands.push(Command::Qwen(
            function,
            operation,
            Box::new(Arguments::with_layout(operation, layout, handles, epsilon)),
        ));
        self.held.extend_from_slice(buffers);
        Ok(())
    }
    pub(in super::super) fn push_scan(
        &mut self,
        stage: GdnQueueStage,
        buffer: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        let source = self.handle_of(buffer, stage.words() * 4)?;
        self.push_scan_range(stage, source, buffer)
    }
    // `held` keeps the whole owner borrowed; `source` may be a fixed subspan of it.
    pub(in super::super) fn push_scan_range(
        &mut self,
        stage: GdnQueueStage,
        source: ffi::BufferHandle,
        owner: &'lease DeviceBuffer<'lease>,
    ) -> Result<()> {
        if self.checks != stage.slot() {
            return Err(Error::InvalidQwenShape);
        }
        let words = stage.words();
        let queue = &*self.queue;
        let status = queue.status_handle()?.checked_subspan(STATUS_BYTES, stage.slot() * 4, 4)?;
        let function = queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.finite;
        self.commands.push(Command::Guard(
            function,
            words as u32,
            ffi::MmqResidentArguments::finite(source, status, 0, words as u32, 0),
        ));
        self.held.push(owner);
        self.checks = stage.slot() + 1;
        Ok(())
    }

    /// Row `row` of a retained batched QKV projection output, scanned as the
    /// first stage of the program. `columns` is the actual whole
    /// `tokens x 10,240` F32 owner of one batched projection; the fixed
    /// 40,960 B row range is derived here (never caller supplied) exactly as the
    /// recurrence derives its Q/K/V ranges from completed whole producers.
    pub fn scan_qkv_columns(&mut self, columns: &'lease DeviceBuffer<'lease>, row: usize) -> Result<()> {
        let result = (|| {
            self.ready(Step::Alpha)?;
            if self.checks != 0 || self.columns.is_some() {
                return Err(Error::InvalidQwenShape);
            }
            let offset = column_row_offset(columns.bytes, row)?;
            let whole = self.handle_of(columns, columns.bytes)?;
            let range = whole.checked_subspan(columns.bytes, offset, QKV_BYTES)?;
            range.validate_projection_extent(QKV_BYTES, 4)?;
            self.push_scan_range(GdnQueueStage::Qkv, range, columns)?;
            self.columns = Some((whole, row, range));
            Ok(())
        })();
        self.latch(result)
    }
    /// Device-only projection output of the Alpha role (48 words).
    pub fn scan_alpha(&mut self, alpha: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::Alpha)?;
            let handle = self.handle_of(alpha, 192)?;
            // Host-imported QKV was already finite-checked by its producer;
            // its slot stays at the reset zero.
            self.checks = self.checks.max(GdnQueueStage::Qkv.slot() + 1);
            self.push_scan(GdnQueueStage::Alpha, alpha)?;
            self.alpha = Some(handle);
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Device-only projection output of the raw Beta role (48 words).
    pub fn scan_beta_raw(&mut self, beta_raw: &'lease DeviceBuffer<'lease>) -> Result<()> {
        let result = (|| {
            self.ready(Step::BetaRaw)?;
            let handle = self.handle_of(beta_raw, 192)?;
            self.push_scan(GdnQueueStage::BetaRaw, beta_raw)?;
            self.beta_raw = Some(handle);
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// Original convolution, then the raw, next-history and H scans in the
    /// legacy readback order.
    pub fn conv_silu(&mut self, buffers: GdnConvBuffers<'lease>) -> Result<()> {
        let GdnConvBuffers { history, qkv, weights, next_history, raw, h } = buffers;
        let result = (|| {
            self.ready(Step::Conv)?;
            if self.columns.is_some() {
                return Err(Error::InvalidQwenShape);
            }
            self.push_stage(CONV, &[history, qkv, weights, next_history, raw, h], 0.0)?;
            self.push_scan(GdnQueueStage::ConvRaw, raw)?;
            self.push_scan(GdnQueueStage::NextHistory, next_history)?;
            self.push_scan(GdnQueueStage::ConvH, h)?;
            self.next_history = next_history.handle;
            self.h = h.handle;
            self.step = self.step.next();
            Ok(())
        })();
        self.latch(result)
    }
    /// The same convolution over the retained, already scanned QKV row. The
    /// whole batched owner is admitted first; only the fixed row range is
    /// derived from it.
    ///
    /// `buffers.qkv` is the whole batched columns owner here.
    pub fn conv_silu_columns(&mut self, buffers: GdnConvBuffers<'lease>, row: usize) -> Result<()> {
        let GdnConvBuffers { history, qkv: columns, weights, next_history, raw, h } = buffers;
        let bufs = [history, columns, weights, next_history, raw, h];
        let result = (|| {
            self.ready(Step::Conv)?;
            let range = self.conv_range(columns, row)?;
            let handles = self.admit_conv(&bufs, range)?;
            self.push_conv(bufs, handles)
        })();
        self.latch(result)
    }
    /// The retained QKV row's range, once `columns` is the very scanned allocation and `row` its scanned row.
    fn conv_range(&self, columns: &DeviceBuffer<'_>, row: usize) -> Result<ffi::BufferHandle> {
        let (whole, scanned_row, range) = self.columns.ok_or(Error::InvalidQwenShape)?;
        if scanned_row != row || columns.handle != Some(whole) {
            return Err(Error::InvalidQwenShape);
        }
        Ok(range)
    }
    /// Admits the whole batched owner; only the fixed row range replaces its handle.
    fn admit_conv(
        &self,
        bufs: &[&'lease DeviceBuffer<'lease>; 6],
        range: ffi::BufferHandle,
    ) -> Result<[ffi::BufferHandle; 9]> {
        let original = Operation::GdnConv.layout();
        let mut layout = original;
        layout.bytes[1] = bufs[1].bytes;
        let queue = &*self.queue;
        let (_, _, owners) = admission(
            queue.context,
            bufs,
            Admission {
                operation: Operation::GdnConv,
                layout: Ok(layout),
                asset: qwen_ffi::asset(Operation::GdnConv),
                epsilon: 0.0,
                in_place: false,
            },
        )?;
        let mut handles = owners;
        handles[1] = range;
        ranges_layout(Operation::GdnConv, original, handles, original.bytes, false)?;
        Ok(handles)
    }
    fn push_conv(&mut self, bufs: [&'lease DeviceBuffer<'lease>; 6], handles: [ffi::BufferHandle; 9]) -> Result<()> {
        let original = Operation::GdnConv.layout();
        let [_, _, _, next_history, raw, h] = bufs;
        let function = self.queue.kernels.as_ref().ok_or(Error::ContextPoisoned)?.qwen[CONV];
        self.commands.push(Command::Qwen(
            function,
            Operation::GdnConv,
            Box::new(Arguments::with_layout(Operation::GdnConv, original, handles, 0.0)),
        ));
        self.held.extend_from_slice(&bufs);
        self.push_scan(GdnQueueStage::ConvRaw, raw)?;
        self.push_scan(GdnQueueStage::NextHistory, next_history)?;
        self.push_scan(GdnQueueStage::ConvH, h)?;
        self.next_history = next_history.handle;
        self.h = h.handle;
        self.step = self.step.next();
        Ok(())
    }
}
