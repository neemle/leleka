//! The KarDecodeLevels owner: opens the module on a context, admits buffers and builds decode / multiply launches,
//! runs them under one drain, and offers decode_to_host / decode_multiply_to_host with status and finite checks.

use super::{
    Admitted, BLOCK_THREADS, Context, DecodeGeometry, DecodeMultiplyBuffers, DeviceBuffer, Error, KarDecodeError,
    KarDecodeLevels, Launch, MultiplyGeometry, MultiplyOperands, Result, STATUS_BYTES, check_status, download,
    f32_bytes, ffi, finite_f32, release_all,
};

impl<'c> KarDecodeLevels<'c> {
    /// Load (once) and return the cached program. Fails closed with
    /// `Unpinned` while the PTX pin is zero.
    pub fn open(context: &'c Context<'c>) -> Result<Self> {
        let kernels = context.kar_levels_kernels()?;
        Ok(Self { context, kernels })
    }

    /// The module is owned by the context and unloaded by `Context::close`.
    pub fn close(self) -> Result<()> {
        Ok(())
    }

    // ------------------------------------------------------------ admission

    pub(super) fn admit(&self, buffer: &DeviceBuffer<'_>, bytes: usize, exact: bool) -> Result<Admitted> {
        if self.context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        if !std::ptr::eq(self.context, buffer.context) {
            return Err(Error::ContextMismatch.into());
        }
        let handle = buffer.handle.ok_or(Error::ContextPoisoned)?;
        if bytes == 0 || if exact { buffer.bytes != bytes } else { buffer.bytes < bytes } {
            return Err(KarDecodeError::Invalid("KAR buffer is smaller than (or differs from) the geometry requires"));
        }
        handle.validate_projection_extent(buffer.bytes, 16)?;
        Ok(Admitted { handle, bytes: buffer.bytes })
    }

    pub(super) fn disjoint(buffers: &[&Admitted]) -> Result<()> {
        for (i, a) in buffers.iter().enumerate() {
            for b in &buffers[i + 1..] {
                if a.handle.overlaps(a.bytes, b.handle, b.bytes) {
                    return Err(Error::OutputAliasesInput.into());
                }
            }
        }
        Ok(())
    }

    // --------------------------------------------------------------- launch

    /// Launch every entry in order and drain with exactly one synchronize.
    /// A launch error stops further launches but still drains and restores.
    pub(super) fn launch_all(&self, mut launches: Vec<Launch>) -> Result<()> {
        let context = self.context;
        if context.poisoned.get() {
            return Err(Error::ContextPoisoned.into());
        }
        let guard = context.enter()?;
        let mut launch = Ok(());
        for (function, grid, block, arguments) in &mut launches {
            launch = context.driver.api.launch_kar_levels(*function, *grid, *block, arguments);
            if launch.is_err() {
                break;
            }
        }
        // Single drain; on sync/restore uncertainty the context is poisoned and
        // the argument tables are forgotten (leaked), not freed.
        context.complete_launch(launch, launches, guard).map_err(Into::into)
    }

    pub(super) fn arguments(pointers: &[&Admitted], scalars: &[u32]) -> Result<ffi::KarLevelsArgs> {
        let mut all: Vec<ffi::KarArgument> = pointers.iter().map(|p| ffi::KarArgument::Pointer(p.handle)).collect();
        all.extend(scalars.iter().copied().map(ffi::KarArgument::Scalar));
        Ok(ffi::KarLevelsArgs::new(&all)?)
    }

    pub(super) fn decode_launch(
        &self,
        packet: &Admitted,
        output: &Admitted,
        status: &Admitted,
        g: &DecodeGeometry,
    ) -> Result<Launch> {
        Ok((
            self.kernels.decode,
            [g.grid(), 1, 1],
            [BLOCK_THREADS, 1, 1],
            Self::arguments(&[packet, output, status], &g.scalars())?,
        ))
    }

    pub(super) fn multiply_launch(&self, operands: MultiplyOperands<'_>, m: &MultiplyGeometry) -> Result<Launch> {
        let MultiplyOperands { weights, input, output, status } = operands;
        Ok((
            self.kernels.multiply,
            [m.rows, m.tokens, 1],
            [BLOCK_THREADS, 1, 1],
            Self::arguments(&[weights, input, output, status], &[m.columns, m.rows])?,
        ))
    }

    /// Decode the staged packet into `output` (F32). `status` must be a zeroed
    /// 4-byte buffer; bits accumulate across launches until the host reads and
    /// clears it. Returns after the single drain; the caller must still read
    /// the status before trusting `output`.
    pub fn decode(
        &self,
        packet: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
        geometry: &DecodeGeometry,
    ) -> Result<()> {
        geometry.validate()?;
        let packet = self.admit(packet, geometry.packet_len(), false)?;
        let output = self.admit(output, geometry.output_len(), false)?;
        let status = self.admit(status, STATUS_BYTES, true)?;
        Self::disjoint(&[&packet, &output, &status])?;
        let launch = self.decode_launch(&packet, &output, &status, geometry)?;
        self.launch_all(vec![launch])
    }

    /// Decode a whole-row window into `weights` and multiply it by `input`
    /// (`[tokens][columns]`) into `output` (`[tokens][rows]`), both kernels
    /// under one drain. `decode.count` must equal `columns * rows`.
    pub fn decode_multiply(
        &self,
        buffers: DecodeMultiplyBuffers<'_, '_>,
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
    ) -> Result<()> {
        let DecodeMultiplyBuffers { packet, weights, input, output, status } = buffers;
        Self::check_window(decode, multiply)?;
        let packet = self.admit(packet, decode.packet_len(), false)?;
        let weights = self.admit(weights, multiply.weights_len(), false)?;
        let input = self.admit(input, multiply.input_len(), false)?;
        let output = self.admit(output, multiply.output_len(), false)?;
        let status = self.admit(status, STATUS_BYTES, true)?;
        Self::disjoint(&[&packet, &weights, &input, &output, &status])?;
        let first = self.decode_launch(&packet, &weights, &status, decode)?;
        let second = self.multiply_launch(
            MultiplyOperands { weights: &weights, input: &input, output: &output, status: &status },
            multiply,
        )?;
        self.launch_all(vec![first, second])
    }

    /// Both geometries are valid and the decoded window is exactly `columns * rows` weights.
    fn check_window(decode: &DecodeGeometry, multiply: &MultiplyGeometry) -> Result<()> {
        decode.validate()?;
        multiply.validate()?;
        if u64::from(decode.count) != u64::from(multiply.columns) * u64::from(multiply.rows) {
            return Err(KarDecodeError::Invalid("KAR decode window is not exactly columns * rows weights"));
        }
        Ok(())
    }

    /// Zero the 4-byte status word.
    pub fn clear_status(&self, status: &mut DeviceBuffer<'_>) -> Result<()> {
        self.admit(status, STATUS_BYTES, true)?;
        status.copy_from(&[0; STATUS_BYTES])?;
        Ok(())
    }

    /// Read the raw status bits (does not interpret them).
    pub fn read_status(&self, status: &DeviceBuffer<'_>) -> Result<u32> {
        self.admit(status, STATUS_BYTES, true)?;
        let mut bytes = [0u8; STATUS_BYTES];
        status.copy_to(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    // ------------------------------------------------------- host-visible API

    /// Stage a packet, decode it and return the F32 window. Allocates and
    /// releases its own scratch (charged to the context budget). Nothing is
    /// returned unless the device status is zero and every value is finite.
    pub fn decode_to_host(&self, geometry: &DecodeGeometry, packet: &[u8]) -> Result<Vec<f32>> {
        geometry.validate()?;
        if packet.len() != geometry.packet_len() {
            return Err(KarDecodeError::Invalid("KAR packet byte length differs from the geometry"));
        }
        let (packet_buffer, mut output_buffer, mut status_buffer) = self.stage_decode(geometry, packet)?;
        self.decode(&packet_buffer, &mut output_buffer, &mut status_buffer, geometry)?;
        let flags = self.read_status(&status_buffer)?;
        let bytes = download(&output_buffer, geometry.output_len())?;
        release_all([packet_buffer, output_buffer, status_buffer])?;
        check_status(flags)?;
        finite_f32(&bytes)
    }

    /// The packet, output and status scratch of `decode_to_host`, with the packet uploaded and the status cleared.
    fn stage_decode(
        &self,
        geometry: &DecodeGeometry,
        packet: &[u8],
    ) -> Result<(DeviceBuffer<'_>, DeviceBuffer<'_>, DeviceBuffer<'_>)> {
        let context = self.context;
        let mut packet_buffer = context.allocate(geometry.packet_len())?;
        let output_buffer = context.allocate(geometry.output_len())?;
        let mut status_buffer = context.allocate(STATUS_BYTES)?;
        packet_buffer.copy_from(packet)?;
        status_buffer.copy_from(&[0; STATUS_BYTES])?;
        Ok((packet_buffer, output_buffer, status_buffer))
    }

    /// `decode_to_host` plus the F32 multiply, one drain; returns
    /// `[tokens][rows]`. `input` is `[tokens][columns]` F32.
    pub fn decode_multiply_to_host(
        &self,
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
        packet: &[u8],
        input: &[f32],
    ) -> Result<Vec<f32>> {
        Self::check_multiply_inputs(decode, multiply, packet, input)?;
        let mut buffers = self.stage_multiply(decode, multiply, packet, input)?;
        self.run_multiply(&mut buffers, decode, multiply)?;
        let flags = self.read_status(&buffers.status)?;
        let bytes = download(&buffers.output, multiply.output_len())?;
        let MultiplyBuffers { packet, weights, input, output, status } = buffers;
        release_all([packet, weights, input, output, status])?;
        check_status(flags)?;
        finite_f32(&bytes)
    }

    fn check_multiply_inputs(
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
        packet: &[u8],
        input: &[f32],
    ) -> Result<()> {
        decode.validate()?;
        multiply.validate()?;
        if packet.len() != decode.packet_len()
            || input.len() * 4 != multiply.input_len()
            || input.iter().any(|v| !v.is_finite())
        {
            return Err(KarDecodeError::Invalid("KAR packet or finite input length differs from the geometry"));
        }
        Ok(())
    }

    fn stage_multiply(
        &self,
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
        packet: &[u8],
        input: &[f32],
    ) -> Result<MultiplyBuffers<'c>> {
        let context = self.context;
        let mut packet_buffer = context.allocate(decode.packet_len())?;
        let weights = context.allocate(multiply.weights_len())?;
        let mut input_buffer = context.allocate(multiply.input_len())?;
        let output = context.allocate(multiply.output_len())?;
        let mut status = context.allocate(STATUS_BYTES)?;
        packet_buffer.copy_from(packet)?;
        input_buffer.copy_from(&f32_bytes(input))?;
        status.copy_from(&[0; STATUS_BYTES])?;
        Ok(MultiplyBuffers { packet: packet_buffer, weights, input: input_buffer, output, status })
    }

    fn run_multiply(
        &self,
        buffers: &mut MultiplyBuffers<'_>,
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
    ) -> Result<()> {
        let operands = DecodeMultiplyBuffers {
            packet: &buffers.packet,
            weights: &mut buffers.weights,
            input: &buffers.input,
            output: &mut buffers.output,
            status: &mut buffers.status,
        };
        self.decode_multiply(operands, decode, multiply)
    }
}

/// The device buffers of one `decode_multiply_to_host` call.
struct MultiplyBuffers<'a> {
    packet: DeviceBuffer<'a>,
    weights: DeviceBuffer<'a>,
    input: DeviceBuffer<'a>,
    output: DeviceBuffer<'a>,
    status: DeviceBuffer<'a>,
}
