//! The vocabulary of the MTP pack: storage kinds, expert matrices, the roles of its tensors, and the `Descriptor`
//! and `Dense` records that describe one tensor.


#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpKind {
    Q8_0,
    Bf16,
    F32,
    Q2_0,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpExpertMatrix {
    Gate,
    Up,
    Down,
}
/// One matrix of one expert of the MTP expert bank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MtpExpertRef {
    pub(crate) expert: u32,
    pub(crate) matrix: MtpExpertMatrix,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MtpRole {
    FcEmbedding,
    FcHidden,
    FinalNorm,
    FinalDown,
    FinalUp,
    AttentionInject,
    AttentionNorm,
    AttentionDown,
    AttentionUp,
    ExpertDown,
    ExpertGateUp,
    Router,
    SharedDown,
    SharedGate,
    SharedUp,
    SharedScalar,
    FfnInject,
    FfnNorm,
    FfnDown,
    FfnUp,
    IndexProjection,
    IndexKeyNorm,
    IndexQueryNorm,
    KeyNorm,
    KeyProjection,
    AttentionOutput,
    QueryNorm,
    QueryProjection,
    ValueProjection,
    EmbeddingNorm,
    HiddenNorm,
}
#[derive(Clone, Copy)]
pub(super) struct Descriptor {
    pub(super) role: MtpRole,
    pub(super) name: &'static str,
    pub(super) source_name: &'static str,
    pub(super) source_file: &'static str,
    pub(super) source_shape: &'static [u64],
    pub(super) source_bytes: u64,
    pub(super) source_sha256: &'static str,
    pub(super) dense: Option<Dense>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Dense {
    pub(super) kind: MtpKind,
    pub(super) rows: usize,
    pub(super) columns: usize,
    pub(super) offset: u64,
    pub(super) bytes: u64,
}
