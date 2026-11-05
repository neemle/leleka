//! Moved out of the parent module by STRA-338: impl KarDecodeLevels.

#[allow(unused_imports)]
use super::*;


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
        if bytes == 0
            || if exact {
                buffer.bytes != bytes
            } else {
                buffer.bytes < bytes
            }
        {
            return Err(KarDecodeError::Invalid(
                "KAR buffer is smaller than (or differs from) the geometry requires",
            ));
        }
        handle.validate_projection_extent(buffer.bytes, 16)?;
        Ok(Admitted {
            handle,
            bytes: buffer.bytes,
        })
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
            launch = context
                .driver
                .api
                .launch_kar_levels(*function, *grid, *block, arguments);
            if launch.is_err() {
                break;
            }
        }
        // Single drain; on sync/restore uncertainty the context is poisoned and
        // the argument tables are forgotten (leaked), not freed.
        context
            .complete_launch(launch, launches, guard)
            .map_err(Into::into)
    }

    pub(super) fn arguments(pointers: &[&Admitted], scalars: &[u32]) -> Result<ffi::KarLevelsArgs> {
        let mut all: Vec<ffi::KarArgument> = pointers
            .iter()
            .map(|p| ffi::KarArgument::Pointer(p.handle))
            .collect();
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

    pub(super) fn multiply_launch(
        &self,
        weights: &Admitted,
        input: &Admitted,
        output: &Admitted,
        status: &Admitted,
        m: &MultiplyGeometry,
    ) -> Result<Launch> {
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
    #[allow(clippy::too_many_arguments)] // closed ABI operands, not caller-selected geometry
    pub fn decode_multiply(
        &self,
        packet: &DeviceBuffer<'_>,
        weights: &mut DeviceBuffer<'_>,
        input: &DeviceBuffer<'_>,
        output: &mut DeviceBuffer<'_>,
        status: &mut DeviceBuffer<'_>,
        decode: &DecodeGeometry,
        multiply: &MultiplyGeometry,
    ) -> Result<()> {
        decode.validate()?;
        multiply.validate()?;
        if u64::from(decode.count) != u64::from(multiply.columns) * u64::from(multiply.rows) {
            return Err(KarDecodeError::Invalid(
                "KAR decode window is not exactly columns * rows weights",
            ));
        }
        let packet = self.admit(packet, decode.packet_len(), false)?;
        let weights = self.admit(weights, multiply.weights_len(), false)?;
        let input = self.admit(input, multiply.input_len(), false)?;
        let output = self.admit(output, multiply.output_len(), false)?;
        let status = self.admit(status, STATUS_BYTES, true)?;
        Self::disjoint(&[&packet, &weights, &input, &output, &status])?;
        let first = self.decode_launch(&packet, &weights, &status, decode)?;
        let second = self.multiply_launch(&weights, &input, &output, &status, multiply)?;
        self.launch_all(vec![first, second])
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
            return Err(KarDecodeError::Invalid(
                "KAR packet byte length differs from the geometry",
            ));
        }
        let context = self.context;
        let mut packet_buffer = context.allocate(geometry.packet_len())?;
        let mut output_buffer = context.allocate(geometry.output_len())?;
        let mut status_buffer = context.allocate(STATUS_BYTES)?;
        packet_buffer.copy_from(packet)?;
        status_buffer.copy_from(&[0; STATUS_BYTES])?;
        self.decode(
            &packet_buffer,
            &mut output_buffer,
            &mut status_buffer,
            geometry,
        )?;
        let flags = self.read_status(&status_buffer)?;
        let bytes = download(&output_buffer, geometry.output_len())?;
        release_all([packet_buffer, output_buffer, status_buffer])?;
        check_status(flags)?;
        finite_f32(&bytes)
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
        decode.validate()?;
        multiply.validate()?;
        if packet.len() != decode.packet_len()
            || input.len() * 4 != multiply.input_len()
            || input.iter().any(|v| !v.is_finite())
        {
            return Err(KarDecodeError::Invalid(
                "KAR packet or finite input length differs from the geometry",
            ));
        }
        let context = self.context;
        let mut packet_buffer = context.allocate(decode.packet_len())?;
        let mut weights = context.allocate(multiply.weights_len())?;
        let mut input_buffer = context.allocate(multiply.input_len())?;
        let mut output_buffer = context.allocate(multiply.output_len())?;
        let mut status_buffer = context.allocate(STATUS_BYTES)?;
        packet_buffer.copy_from(packet)?;
        input_buffer.copy_from(&f32_bytes(input))?;
        status_buffer.copy_from(&[0; STATUS_BYTES])?;
        self.decode_multiply(
            &packet_buffer,
            &mut weights,
            &input_buffer,
            &mut output_buffer,
            &mut status_buffer,
            decode,
            multiply,
        )?;
        let flags = self.read_status(&status_buffer)?;
        let bytes = download(&output_buffer, multiply.output_len())?;
        release_all([
            packet_buffer,
            weights,
            input_buffer,
            output_buffer,
            status_buffer,
        ])?;
        check_status(flags)?;
        finite_f32(&bytes)
    }

    /// One routed expert FFN for a single token, entirely on the device and
    /// under one drain: `down(silu(gate(x)) * up(x))`, every matrix decoded
    /// from KAR at its own planned level into one reused F32 scratch. Returns
    /// the `hidden` outputs only if the device status is zero and every value
    /// is finite. Scratch is allocated and released here (budget charged).
    pub fn expert_mlp_to_host(
        &self,
        gate: &KarMatrix<'_>,
        up: &KarMatrix<'_>,
        down: &KarMatrix<'_>,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let ExpertShape { hidden, ff } =
            ExpertShape::from_matrices(&gate.shape, &up.shape, &down.shape)?;
        for matrix in [gate, up, down] {
            matrix.geometry.validate()?;
            matrix.shape.validate()?;
            if matrix.packet.len() != matrix.geometry.packet_len()
                || u64::from(matrix.geometry.count)
                    != u64::from(matrix.shape.columns) * u64::from(matrix.shape.rows)
            {
                return Err(KarDecodeError::Invalid(
                    "KAR expert packet or window differs from its matrix shape",
                ));
            }
        }
        if input.len() != hidden as usize || input.iter().any(|v| !v.is_finite()) {
            return Err(KarDecodeError::Invalid(
                "KAR expert input must be exactly `hidden` finite values",
            ));
        }
        let context = self.context;
        let weights_bytes = [gate, up, down]
            .iter()
            .map(|m| m.shape.weights_len())
            .max()
            .unwrap_or(0);
        let (hidden_bytes, ff_bytes) = (hidden as usize * 4, ff as usize * 4);
        let mut packets = [
            context.allocate(gate.geometry.packet_len())?,
            context.allocate(up.geometry.packet_len())?,
            context.allocate(down.geometry.packet_len())?,
        ];
        let weights = context.allocate(weights_bytes)?;
        let mut x = context.allocate(hidden_bytes)?;
        let gate_out = context.allocate(ff_bytes)?;
        let up_out = context.allocate(ff_bytes)?;
        let act = context.allocate(ff_bytes)?;
        let out = context.allocate(hidden_bytes)?;
        let mut status = context.allocate(STATUS_BYTES)?;
        for (buffer, matrix) in packets.iter_mut().zip([gate, up, down]) {
            buffer.copy_from(matrix.packet)?;
        }
        x.copy_from(&f32_bytes(input))?;
        status.copy_from(&[0; STATUS_BYTES])?;

        let [p_gate, p_up, p_down] = &packets;
        let a_gate_p = self.admit(p_gate, gate.geometry.packet_len(), false)?;
        let a_up_p = self.admit(p_up, up.geometry.packet_len(), false)?;
        let a_down_p = self.admit(p_down, down.geometry.packet_len(), false)?;
        let a_weights = self.admit(&weights, weights_bytes, false)?;
        let a_x = self.admit(&x, hidden_bytes, false)?;
        let a_gate_out = self.admit(&gate_out, ff_bytes, false)?;
        let a_up_out = self.admit(&up_out, ff_bytes, false)?;
        let a_act = self.admit(&act, ff_bytes, false)?;
        let a_out = self.admit(&out, hidden_bytes, false)?;
        let a_status = self.admit(&status, STATUS_BYTES, true)?;
        Self::disjoint(&[
            &a_gate_p,
            &a_up_p,
            &a_down_p,
            &a_weights,
            &a_x,
            &a_gate_out,
            &a_up_out,
            &a_act,
            &a_out,
            &a_status,
        ])?;
        let swiglu = (
            self.kernels.swiglu,
            [ff.div_ceil(BLOCK_THREADS), 1, 1],
            [BLOCK_THREADS, 1, 1],
            Self::arguments(&[&a_gate_out, &a_up_out, &a_act, &a_status], &[ff])?,
        );
        // Stream order serializes the shared weight scratch: each multiply
        // finishes reading it before the next decode overwrites it.
        let launches = vec![
            self.decode_launch(&a_gate_p, &a_weights, &a_status, &gate.geometry)?,
            self.multiply_launch(&a_weights, &a_x, &a_gate_out, &a_status, &gate.shape)?,
            self.decode_launch(&a_up_p, &a_weights, &a_status, &up.geometry)?,
            self.multiply_launch(&a_weights, &a_x, &a_up_out, &a_status, &up.shape)?,
            swiglu,
            self.decode_launch(&a_down_p, &a_weights, &a_status, &down.geometry)?,
            self.multiply_launch(&a_weights, &a_act, &a_out, &a_status, &down.shape)?,
        ];
        self.launch_all(launches)?;
        let flags = self.read_status(&status)?;
        let bytes = download(&out, hidden_bytes)?;
        let [p0, p1, p2] = packets;
        release_all([p0, p1, p2, weights, x, gate_out, up_out, act, out, status])?;
        check_status(flags)?;
        finite_f32(&bytes)
    }
}
