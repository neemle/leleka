//! The phases of the retained attention proof (one body per phase, STRA-338).

use super::{
    AttendInput, Cell, Context, DenseGeometry, DeviceBuffer, Error, KvWindow, Q, Rc, RetainedAttended, RetainedGated,
    attend_retained, exact, gate_retained, geometry, half_kv, original_transfer_chain, out_weights, upload_bytes,
};
// used only with some cargo features of this crate
#[allow(unused_imports)]
use super::{
    DenseFormat, DenseKv, Driver, ModelBinding, MoeWeightCache, MtpAttentionRead, MtpFrame, MtpKind, MtpRole,
    MtpSession, ProjectionKind, ProjectionSpec, QwenSession, Result, Stage, attend, release,
};

/// One context and the shared failure bit every phase works against.
pub(super) struct Env<'c> {
    pub(super) context: &'c Context<'c>,
    pub(super) failed: Rc<Cell<bool>>,
}

/// The one-cell window and the constant query/gate of the refusal phases.
pub(super) struct Tiny {
    query: Vec<f32>,
    gate: Vec<f32>,
    keys: Vec<u8>,
    values: Vec<u8>,
    shape: DenseGeometry,
}

impl Tiny {
    pub(super) fn new() -> Self {
        let (keys, values) = half_kv(1, false);
        Self { query: vec![0.125; Q], gate: vec![0.25; Q], keys, values, shape: geometry(0).unwrap() }
    }
    /// The one-cell key and value window.
    fn window(&self) -> KvWindow<'_> {
        KvWindow { keys: &self.keys, values: &self.values }
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn pair_inputs(zero: bool) -> (Vec<f32>, Vec<f32>) {
    let query = (0..Q)
        .map(|i| if zero { if i % 2 == 0 { -0. } else { 0. } } else { (i % 17) as f32 / 64. - 8. / 64. })
        .collect();
    let gate =
        (0..Q).map(|i| if zero { if i % 2 == 0 { -0. } else { 0. } } else { (i % 13) as f32 / 8. - 6. / 8. }).collect();
    (query, gate)
}

impl<'c> Env<'c> {
    fn pair_case(&self, matrix: &DeviceBuffer<'_>, position: u32, zero: bool) {
        let context = self.context;
        let shape = geometry(u64::from(position)).unwrap();
        let (query, gate) = pair_inputs(zero);
        let (query_bits, gate_bits) = (bits(&query), bits(&gate));
        let (keys, values) = half_kv(shape.width, zero);
        let attend = AttendInput { query: &query, keys: &keys, values: &values, position };
        let legacy = original_transfer_chain(context, attend, &gate, matrix);
        let charged = context.allocated_bytes();
        let window = KvWindow { keys: &keys, values: &values };
        let attended = attend_retained(context, &query, window, &shape, self.failed.clone()).unwrap();
        exact(attended.values(), &legacy.0);
        assert_eq!(context.allocated_bytes(), charged + Q * 4);
        let gated = gate_retained(context, attended, &gate).unwrap();
        exact(gated.values(), &legacy.1);
        assert_eq!(context.allocated_bytes(), charged + Q * 4);
        let mut actual_bytes = vec![0; Q * 4];
        gated.buffer(context).unwrap().copy_to(&mut actual_bytes).unwrap();
        assert_eq!(actual_bytes, legacy.1.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let actual = crate::qwen_forward::mtp::project_attention_out_numeric(context, matrix, &gated).unwrap();
        exact(&actual, &legacy.2);
        gated.close().unwrap();
        assert_eq!(context.allocated_bytes(), charged);
        assert_eq!(bits(&query), query_bits);
        assert_eq!(bits(&gate), gate_bits);
        println!("MTP_RETAINED PAIR width={} zero={zero} exact_words=14848", shape.width);
    }
    pub(super) fn pair_cases(&self) {
        let weights = out_weights();
        let matrix = upload_bytes(self.context, &weights).unwrap();
        for (position, zero) in [(0u32, false), (64, true)] {
            self.pair_case(&matrix, position, zero);
        }
        let mut unchanged = vec![0; weights.len()];
        matrix.copy_to(&mut unchanged).unwrap();
        assert_eq!(unchanged, weights);
        matrix.release().unwrap();
        assert_eq!(self.context.allocated_bytes(), 0);
    }
    pub(super) fn attend_shape_refusals(&self, t: &Tiny) {
        let (context, shape, failed) = (self.context, &t.shape, &self.failed);
        let attend = |query: &[f32], keys: &[u8], values: &[u8]| {
            attend_retained(context, query, KvWindow { keys, values }, shape, failed.clone()).err()
        };
        assert_eq!(attend(&t.query[..Q - 1], &t.keys, &t.values), Some(Error::InvalidDimension));
        let mut bad_query = t.query.clone();
        bad_query[Q - 1] = f32::from_bits(0x7fc00001);
        assert_eq!(attend(&bad_query, &t.keys, &t.values), Some(Error::NonFinite));
        assert_eq!(attend(&t.query, &t.keys[..1022], &t.values), Some(Error::InvalidDimension));
        let mut bad_keys = t.keys.clone();
        bad_keys[1022..].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert_eq!(attend(&t.query, &bad_keys, &t.values), Some(Error::NonFinite));
        let mut bad_values = t.values.clone();
        bad_values[1022..].copy_from_slice(&0x7e01u16.to_le_bytes());
        assert_eq!(attend(&t.query, &t.keys, &bad_values), Some(Error::NonFinite));
    }
    pub(super) fn attend_overflow_refusal(&self, t: &Tiny) {
        // All operands are finite, but the original F32 dot overflows. The actual
        // retained attention's full D2H rejects before a gate can mask the failure.
        assert_eq!(
            attend_retained(
                self.context,
                &vec![f32::MAX; Q],
                KvWindow { keys: &0x7bffu16.to_le_bytes().repeat(512), values: &t.values },
                &t.shape,
                self.failed.clone()
            )
            .err(),
            Some(Error::NonFinite)
        );
        assert_eq!(self.context.allocated_bytes(), 0);
        assert!(!self.failed.get());
    }
    fn attended(&self, t: &Tiny) -> RetainedAttended<'c> {
        attend_retained(self.context, &t.query, t.window(), &t.shape, self.failed.clone()).unwrap()
    }
    pub(super) fn abandoned_owners(&self, t: &Tiny) {
        // Successful abandoned owners exercise the new Drop fallback. This is
        // ownership/abort evidence only, not an additional numeric oracle pair.
        let context = self.context;
        self.attended(t).close().unwrap();
        assert_eq!(context.allocated_bytes(), 0);
        let abandoned = gate_retained(context, self.attended(t), &t.gate).unwrap();
        assert_eq!(context.allocated_bytes(), Q * 4);
        drop(abandoned);
        assert_eq!(context.allocated_bytes(), 0);
        assert!(!self.failed.get());
    }
    pub(super) fn gate_refusals(&self, t: &Tiny, foreign: &Context<'_>) {
        let context = self.context;
        let mut bad_gate = t.gate.clone();
        bad_gate[Q - 1] = f32::NAN;
        for malformed in [&bad_gate[..], &t.gate[..Q - 1]] {
            let expected = if malformed.len() == Q { Error::NonFinite } else { Error::InvalidDimension };
            assert_eq!(gate_retained(context, self.attended(t), malformed).err(), Some(expected));
            assert_eq!(context.allocated_bytes(), 0);
        }
        assert_eq!(gate_retained(foreign, self.attended(t), &t.gate).err(), Some(Error::IdentityMismatch));
        assert_eq!(context.allocated_bytes(), 0);
        assert_eq!(foreign.allocated_bytes(), 0);
    }
    /// The malformed Out weights and the foreign context refuse; returns the live gated owner and the bad-weights
    /// matrix for the failure-policy phase.
    pub(super) fn out_refusals(&self, t: &Tiny, foreign: &Context<'_>) -> (RetainedGated<'c>, DeviceBuffer<'c>) {
        let context = self.context;
        let gated = gate_retained(context, self.attended(t), &t.gate).unwrap();
        assert_eq!(gated.buffer(foreign).err(), Some(Error::IdentityMismatch));
        let malformed = upload_bytes(context, &[0; 2]).unwrap();
        let charged = context.allocated_bytes();
        let refused = crate::qwen_forward::mtp::project_attention_out_numeric(context, &malformed, &gated).err();
        assert_eq!(refused, Some(Error::InvalidDimension));
        assert_eq!(context.allocated_bytes(), charged);
        malformed.release().unwrap();
        let mut bad_weights = out_weights();
        let end = bad_weights.len();
        bad_weights[end - 34..end - 32].copy_from_slice(&0x7c00u16.to_le_bytes());
        let matrix = upload_bytes(context, &bad_weights).unwrap();
        let charged = context.allocated_bytes();
        let refused = crate::qwen_forward::mtp::project_attention_out_numeric(context, &matrix, &gated).err();
        assert_eq!(refused, Some(Error::NonFinite));
        assert_eq!(context.allocated_bytes(), charged);
        assert!(!self.failed.get());
        (gated, matrix)
    }
    /// Explicit shared-policy flag, not injected device failure. No operation
    /// may clear it; teardown still frees the actual successful owner and matrix.
    pub(super) fn failed_policy(&self, t: &Tiny, gated: RetainedGated<'c>, matrix: DeviceBuffer<'c>) {
        let context = self.context;
        let charged = context.allocated_bytes();
        self.failed.set(true);
        assert_eq!(
            attend_retained(context, &t.query, t.window(), &t.shape, self.failed.clone()).err(),
            Some(Error::CudaExecution)
        );
        assert_eq!(gated.buffer(context).err(), Some(Error::CudaExecution));
        let refused = crate::qwen_forward::mtp::project_attention_out_numeric(context, &matrix, &gated).err();
        assert_eq!(refused, Some(Error::CudaExecution));
        assert_eq!(context.allocated_bytes(), charged);
        assert_eq!(gated.close(), Err(Error::CudaExecution));
        matrix.release().unwrap();
        assert!(self.failed.get());
        assert_eq!(context.allocated_bytes(), 0);
    }
}
