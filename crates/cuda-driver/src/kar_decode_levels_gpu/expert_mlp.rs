//! Single-token routed expert FFN on the GPU from KAR-packed matrices: buffer allocation and admission, the
//! gate / up / SwiGLU / down launch sequence and the host read-back of the checked output (expert_mlp_to_host).

use super::{
    Admitted, BLOCK_THREADS, Context, DeviceBuffer, ExpertShape, KarDecodeError, KarDecodeLevels, KarMatrix, Launch,
    MultiplyOperands, Result, STATUS_BYTES, check_status, download, f32_bytes, finite_f32, release_all,
};

/// Byte sizes of the reused scratch of one expert FFN.
#[derive(Clone, Copy)]
struct ExpertSizes {
    weights: usize,
    hidden: usize,
    ff: usize,
}

struct ExpertBuffers<'a> {
    packets: [DeviceBuffer<'a>; 3],
    weights: DeviceBuffer<'a>,
    x: DeviceBuffer<'a>,
    gate_out: DeviceBuffer<'a>,
    up_out: DeviceBuffer<'a>,
    act: DeviceBuffer<'a>,
    out: DeviceBuffer<'a>,
    status: DeviceBuffer<'a>,
}

struct ExpertAdmitted {
    packets: [Admitted; 3],
    weights: Admitted,
    x: Admitted,
    gate_out: Admitted,
    up_out: Admitted,
    act: Admitted,
    out: Admitted,
    status: Admitted,
}

impl<'a> ExpertBuffers<'a> {
    fn allocate_packets(context: &'a Context<'a>, matrices: [&KarMatrix<'_>; 3]) -> Result<[DeviceBuffer<'a>; 3]> {
        let [gate, up, down] = matrices;
        Ok([
            context.allocate(gate.geometry.packet_len())?,
            context.allocate(up.geometry.packet_len())?,
            context.allocate(down.geometry.packet_len())?,
        ])
    }

    /// `[weights, x, gate_out, up_out, act, out, status]`.
    fn allocate_scratch(context: &'a Context<'a>, sizes: ExpertSizes) -> Result<[DeviceBuffer<'a>; 7]> {
        Ok([
            context.allocate(sizes.weights)?,
            context.allocate(sizes.hidden)?,
            context.allocate(sizes.ff)?,
            context.allocate(sizes.ff)?,
            context.allocate(sizes.ff)?,
            context.allocate(sizes.hidden)?,
            context.allocate(STATUS_BYTES)?,
        ])
    }

    fn stage(
        context: &'a Context<'a>,
        matrices: [&KarMatrix<'_>; 3],
        input: &[f32],
        sizes: ExpertSizes,
    ) -> Result<Self> {
        let mut packets = Self::allocate_packets(context, matrices)?;
        let [weights, mut x, gate_out, up_out, act, out, mut status] = Self::allocate_scratch(context, sizes)?;
        for (buffer, matrix) in packets.iter_mut().zip(matrices) {
            buffer.copy_from(matrix.packet)?;
        }
        x.copy_from(&f32_bytes(input))?;
        status.copy_from(&[0; STATUS_BYTES])?;
        Ok(Self { packets, weights, x, gate_out, up_out, act, out, status })
    }
}

impl<'c> KarDecodeLevels<'c> {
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
        let ExpertShape { hidden, ff } = Self::check_expert(gate, up, down, input)?;
        let matrices = [gate, up, down];
        let weights = matrices.iter().map(|m| m.shape.weights_len()).max().unwrap_or(0);
        let sizes = ExpertSizes { weights, hidden: hidden as usize * 4, ff: ff as usize * 4 };
        let buffers = ExpertBuffers::stage(self.context, matrices, input, sizes)?;
        let admitted = self.admit_expert(&buffers, matrices, sizes)?;
        let launches = self.expert_launches(&admitted, matrices, ff)?;
        self.finish_expert(launches, buffers, sizes.hidden)
    }

    fn check_expert(
        gate: &KarMatrix<'_>,
        up: &KarMatrix<'_>,
        down: &KarMatrix<'_>,
        input: &[f32],
    ) -> Result<ExpertShape> {
        let shape = ExpertShape::from_matrices(&gate.shape, &up.shape, &down.shape)?;
        for matrix in [gate, up, down] {
            Self::check_expert_matrix(matrix)?;
        }
        if input.len() != shape.hidden as usize || input.iter().any(|v| !v.is_finite()) {
            return Err(KarDecodeError::Invalid("KAR expert input must be exactly `hidden` finite values"));
        }
        Ok(shape)
    }

    fn check_expert_matrix(matrix: &KarMatrix<'_>) -> Result<()> {
        matrix.geometry.validate()?;
        matrix.shape.validate()?;
        if matrix.packet.len() != matrix.geometry.packet_len()
            || u64::from(matrix.geometry.count) != u64::from(matrix.shape.columns) * u64::from(matrix.shape.rows)
        {
            return Err(KarDecodeError::Invalid("KAR expert packet or window differs from its matrix shape"));
        }
        Ok(())
    }

    fn admit_expert(
        &self,
        buffers: &ExpertBuffers<'_>,
        matrices: [&KarMatrix<'_>; 3],
        sizes: ExpertSizes,
    ) -> Result<ExpertAdmitted> {
        let packets = self.admit_packets(&buffers.packets, matrices)?;
        let [weights, x, gate_out, up_out, act, out, status] = self.admit_scratch(buffers, sizes)?;
        let [a_gate_p, a_up_p, a_down_p] = &packets;
        Self::disjoint(&[a_gate_p, a_up_p, a_down_p, &weights, &x, &gate_out, &up_out, &act, &out, &status])?;
        Ok(ExpertAdmitted { packets, weights, x, gate_out, up_out, act, out, status })
    }

    fn admit_packets(&self, packets: &[DeviceBuffer<'_>; 3], matrices: [&KarMatrix<'_>; 3]) -> Result<[Admitted; 3]> {
        let [p_gate, p_up, p_down] = packets;
        let [gate, up, down] = matrices;
        Ok([
            self.admit(p_gate, gate.geometry.packet_len(), false)?,
            self.admit(p_up, up.geometry.packet_len(), false)?,
            self.admit(p_down, down.geometry.packet_len(), false)?,
        ])
    }

    /// `[weights, x, gate_out, up_out, act, out, status]`.
    fn admit_scratch(&self, buffers: &ExpertBuffers<'_>, sizes: ExpertSizes) -> Result<[Admitted; 7]> {
        Ok([
            self.admit(&buffers.weights, sizes.weights, false)?,
            self.admit(&buffers.x, sizes.hidden, false)?,
            self.admit(&buffers.gate_out, sizes.ff, false)?,
            self.admit(&buffers.up_out, sizes.ff, false)?,
            self.admit(&buffers.act, sizes.ff, false)?,
            self.admit(&buffers.out, sizes.hidden, false)?,
            self.admit(&buffers.status, STATUS_BYTES, true)?,
        ])
    }

    fn expert_launches(&self, a: &ExpertAdmitted, matrices: [&KarMatrix<'_>; 3], ff: u32) -> Result<Vec<Launch>> {
        let [gate, up, down] = matrices;
        let [a_gate_p, a_up_p, a_down_p] = &a.packets;
        let swiglu = (
            self.kernels.swiglu,
            [ff.div_ceil(BLOCK_THREADS), 1, 1],
            [BLOCK_THREADS, 1, 1],
            Self::arguments(&[&a.gate_out, &a.up_out, &a.act, &a.status], &[ff])?,
        );
        // Stream order serializes the shared weight scratch: each multiply
        // finishes reading it before the next decode overwrites it.
        Ok(vec![
            self.decode_launch(a_gate_p, &a.weights, &a.status, &gate.geometry)?,
            self.multiply_launch(
                MultiplyOperands { weights: &a.weights, input: &a.x, output: &a.gate_out, status: &a.status },
                &gate.shape,
            )?,
            self.decode_launch(a_up_p, &a.weights, &a.status, &up.geometry)?,
            self.multiply_launch(
                MultiplyOperands { weights: &a.weights, input: &a.x, output: &a.up_out, status: &a.status },
                &up.shape,
            )?,
            swiglu,
            self.decode_launch(a_down_p, &a.weights, &a.status, &down.geometry)?,
            self.multiply_launch(
                MultiplyOperands { weights: &a.weights, input: &a.act, output: &a.out, status: &a.status },
                &down.shape,
            )?,
        ])
    }

    fn finish_expert(
        &self,
        launches: Vec<Launch>,
        buffers: ExpertBuffers<'_>,
        hidden_bytes: usize,
    ) -> Result<Vec<f32>> {
        self.launch_all(launches)?;
        let flags = self.read_status(&buffers.status)?;
        let bytes = download(&buffers.out, hidden_bytes)?;
        let ExpertBuffers { packets: [p0, p1, p2], weights, x, gate_out, up_out, act, out, status } = buffers;
        release_all([p0, p1, p2, weights, x, gate_out, up_out, act, out, status])?;
        check_status(flags)?;
        finite_f32(&bytes)
    }
}
