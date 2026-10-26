//! Isolated, unadmitted upstream MMQ experiment. No serving dispatcher selects it.
use super::*;
#[path = "mmq_original_weights.rs"]
mod original_weights;
use std::ffi::CStr;

/// Explicit numerical profiles; none is selected by serving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmqProfile {
    CompleteTiles,
    OriginalStreamK,
    OriginalAdaptive,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmqFormat {
    Iq3XxsGateUp,
    Iq2SGateUp,
    Iq4NlDown,
    Q2Down,
    Iq3SGateUp,
    Iq4XsGateUp,
    Iq4NlGateUp,
}
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub rows: u32,
    pub columns: u32,
    pub qk: u32,
    pub block_bytes: usize,
    pub raw_weight: usize,
    pub weight: usize,
    pub input: usize,
    pub packed: usize,
    pub payload: usize,
    pub output: usize,
    pub shared: u32,
    pub padded_columns: u32,
    pub tokens: u32,
    pub tile: Tile,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tile {
    J8,
    J16,
    J24,
    J32,
    J40,
    J48,
    J64,
}
impl Tile {
    const ALL: [Self; 7] = [
        Self::J8,
        Self::J16,
        Self::J24,
        Self::J32,
        Self::J40,
        Self::J48,
        Self::J64,
    ];
    pub(crate) fn width(self) -> u32 {
        match self {
            Self::J8 => 8,
            Self::J16 => 16,
            Self::J24 => 24,
            Self::J32 => 32,
            Self::J40 => 40,
            Self::J48 => 48,
            Self::J64 => 64,
        }
    }
    pub(crate) fn index(self) -> usize {
        match self {
            Self::J8 => 0,
            Self::J16 => 1,
            Self::J24 => 2,
            Self::J32 => 3,
            Self::J40 => 4,
            Self::J48 => 5,
            Self::J64 => 6,
        }
    }
    fn original(tokens: u32) -> Result<Self> {
        if !(1..=64).contains(&tokens) {
            return Err(Error::InvalidProjectionShape);
        }
        // All seven actual accepted configurations fit admitted shared capacity.
        // Original host stops at the first strictly improving one-column tile.
        Self::ALL
            .into_iter()
            .find(|j| tokens <= j.width())
            .ok_or(Error::InvalidProjectionShape)
    }
}
type TileFunctions = [[ffi::FunctionHandle; 7]; 4];

impl MmqFormat {
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Iq3XxsGateUp => 0,
            Self::Iq2SGateUp => 1,
            Self::Iq4NlDown => 2,
            Self::Q2Down => 3,
            Self::Iq3SGateUp => 4,
            Self::Iq4XsGateUp => 5,
            Self::Iq4NlGateUp => 2,
        }
    }
    pub(crate) fn entry(self, tile: Tile) -> &'static CStr {
        match (self,tile) {
        (Self::Iq3XxsGateUp,Tile::J8)=>c"_Z9mul_mat_qIL9ggml_type18ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3XxsGateUp,Tile::J16)=>c"_Z9mul_mat_qIL9ggml_type18ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3XxsGateUp,Tile::J24)=>c"_Z9mul_mat_qIL9ggml_type18ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3XxsGateUp,Tile::J32)=>c"_Z9mul_mat_qIL9ggml_type18ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3XxsGateUp,Tile::J40)=>c"_Z9mul_mat_qIL9ggml_type18ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3XxsGateUp,Tile::J48)=>c"_Z9mul_mat_qIL9ggml_type18ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3XxsGateUp,Tile::J64)=>c"_Z9mul_mat_qIL9ggml_type18ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq2SGateUp,Tile::J8)=>c"_Z9mul_mat_qIL9ggml_type22ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq2SGateUp,Tile::J16)=>c"_Z9mul_mat_qIL9ggml_type22ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq2SGateUp,Tile::J24)=>c"_Z9mul_mat_qIL9ggml_type22ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq2SGateUp,Tile::J32)=>c"_Z9mul_mat_qIL9ggml_type22ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq2SGateUp,Tile::J40)=>c"_Z9mul_mat_qIL9ggml_type22ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq2SGateUp,Tile::J48)=>c"_Z9mul_mat_qIL9ggml_type22ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq2SGateUp,Tile::J64)=>c"_Z9mul_mat_qIL9ggml_type22ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlDown,Tile::J8)=>c"_Z9mul_mat_qIL9ggml_type20ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlDown,Tile::J16)=>c"_Z9mul_mat_qIL9ggml_type20ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlDown,Tile::J24)=>c"_Z9mul_mat_qIL9ggml_type20ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlDown,Tile::J32)=>c"_Z9mul_mat_qIL9ggml_type20ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlDown,Tile::J40)=>c"_Z9mul_mat_qIL9ggml_type20ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlDown,Tile::J48)=>c"_Z9mul_mat_qIL9ggml_type20ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlDown,Tile::J64)=>c"_Z9mul_mat_qIL9ggml_type20ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Q2Down,Tile::J8)=>c"_Z9mul_mat_qIL9ggml_type42ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Q2Down,Tile::J16)=>c"_Z9mul_mat_qIL9ggml_type42ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Q2Down,Tile::J24)=>c"_Z9mul_mat_qIL9ggml_type42ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Q2Down,Tile::J32)=>c"_Z9mul_mat_qIL9ggml_type42ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Q2Down,Tile::J40)=>c"_Z9mul_mat_qIL9ggml_type42ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Q2Down,Tile::J48)=>c"_Z9mul_mat_qIL9ggml_type42ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Q2Down,Tile::J64)=>c"_Z9mul_mat_qIL9ggml_type42ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3SGateUp,Tile::J8)=>c"_Z9mul_mat_qIL9ggml_type21ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3SGateUp,Tile::J16)=>c"_Z9mul_mat_qIL9ggml_type21ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3SGateUp,Tile::J24)=>c"_Z9mul_mat_qIL9ggml_type21ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3SGateUp,Tile::J32)=>c"_Z9mul_mat_qIL9ggml_type21ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3SGateUp,Tile::J40)=>c"_Z9mul_mat_qIL9ggml_type21ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3SGateUp,Tile::J48)=>c"_Z9mul_mat_qIL9ggml_type21ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq3SGateUp,Tile::J64)=>c"_Z9mul_mat_qIL9ggml_type21ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4XsGateUp,Tile::J8)=>c"_Z9mul_mat_qIL9ggml_type23ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4XsGateUp,Tile::J16)=>c"_Z9mul_mat_qIL9ggml_type23ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4XsGateUp,Tile::J24)=>c"_Z9mul_mat_qIL9ggml_type23ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4XsGateUp,Tile::J32)=>c"_Z9mul_mat_qIL9ggml_type23ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4XsGateUp,Tile::J40)=>c"_Z9mul_mat_qIL9ggml_type23ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4XsGateUp,Tile::J48)=>c"_Z9mul_mat_qIL9ggml_type23ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4XsGateUp,Tile::J64)=>c"_Z9mul_mat_qIL9ggml_type23ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        (Self::Iq4NlGateUp,tile)=>Self::Iq4NlDown.entry(tile),
    }
    }
    pub(crate) fn fixup_entry(self, tile: Tile) -> &'static CStr {
        match (self,tile) {
        (Self::Iq3XxsGateUp,Tile::J8)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3XxsGateUp,Tile::J16)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3XxsGateUp,Tile::J24)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3XxsGateUp,Tile::J32)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3XxsGateUp,Tile::J40)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3XxsGateUp,Tile::J48)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3XxsGateUp,Tile::J64)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq2SGateUp,Tile::J8)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq2SGateUp,Tile::J16)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq2SGateUp,Tile::J24)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq2SGateUp,Tile::J32)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq2SGateUp,Tile::J40)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq2SGateUp,Tile::J48)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq2SGateUp,Tile::J64)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlDown,Tile::J8)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlDown,Tile::J16)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlDown,Tile::J24)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlDown,Tile::J32)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlDown,Tile::J40)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlDown,Tile::J48)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlDown,Tile::J64)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Q2Down,Tile::J8)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Q2Down,Tile::J16)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Q2Down,Tile::J24)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Q2Down,Tile::J32)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Q2Down,Tile::J40)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Q2Down,Tile::J48)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Q2Down,Tile::J64)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3SGateUp,Tile::J8)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3SGateUp,Tile::J16)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3SGateUp,Tile::J24)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3SGateUp,Tile::J32)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3SGateUp,Tile::J40)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3SGateUp,Tile::J48)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq3SGateUp,Tile::J64)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4XsGateUp,Tile::J8)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4XsGateUp,Tile::J16)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4XsGateUp,Tile::J24)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4XsGateUp,Tile::J32)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4XsGateUp,Tile::J40)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4XsGateUp,Tile::J48)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4XsGateUp,Tile::J64)=>c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        (Self::Iq4NlGateUp,tile)=>Self::Iq4NlDown.fixup_entry(tile),
    }
    }
    pub(crate) fn layout(self, tokens: u32) -> Result<Layout> {
        if !(1..=64).contains(&tokens) {
            return Err(Error::InvalidProjectionShape);
        }
        let (rows, columns, qk, block_bytes, shared): (u32, u32, u32, usize, u32) = match self {
            Self::Iq3XxsGateUp => (640, 2560, 256, 98, 48384),
            Self::Iq2SGateUp => (640, 2560, 256, 82, 52480),
            Self::Iq4NlDown => (2560, 640, 32, 18, 48384),
            Self::Q2Down => (2560, 640, 64, 18, 48384),
            Self::Iq3SGateUp => (640, 2560, 256, 110, 48384),
            Self::Iq4XsGateUp => (640, 2560, 256, 136, 48384),
            Self::Iq4NlGateUp => (640, 2560, 32, 18, 48384),
        };
        let padded_columns = columns.div_ceil(512) * 512;
        let raw_weight = (rows * (columns / qk)) as usize * block_bytes;
        let weight = raw_weight + ((padded_columns - columns) / qk) as usize * block_bytes;
        let payload = (padded_columns / 128 * tokens) as usize * 144;
        Ok(Layout {
            rows,
            columns,
            qk,
            block_bytes,
            raw_weight,
            weight,
            input: (columns * tokens * 4) as usize,
            packed: payload + 64 * 144,
            payload,
            output: (rows * tokens * 4) as usize,
            shared,
            padded_columns,
            tokens,
            tile: Tile::J64,
        })
    }
    fn adaptive_layout(self, tokens: u32, profile: MmqProfile) -> Result<Layout> {
        let mut l = self.layout(tokens)?;
        l.tile = match profile {
            MmqProfile::OriginalAdaptive => Tile::original(tokens)?,
            _ => Tile::J64,
        };
        let j = l.tile.width();
        let stride = if self == Self::Iq2SGateUp { 84 } else { 76 };
        l.shared = 128 * stride * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024;
        Ok(l)
    }
}
pub(crate) const QUANT_ENTRY: &CStr =
    c"_Z17quantize_mmq_q8_1IL18mmq_q8_1_ds_layout0ELb0EEvPKfPKiPvllllliii";
pub(crate) fn asset(kind: u32) -> Result<&'static [u8]> {
    if matches!(kind, 5 | 6) {
        return original_formats_asset(kind);
    }
    static VERIFIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static MUL: &[u8] = include_bytes!("mmq-selected.ptx");
    static QUANT: &[u8] = include_bytes!("quantize-d4-selected.ptx");
    static FIXUP: &[u8] = include_bytes!("mmq-fixup-selected.ptx");
    static ADAPTIVE: &[u8] = include_bytes!("mmq-adaptive-selected.ptx");
    static ADAPTIVE_FIXUP: &[u8] = include_bytes!("mmq-adaptive-fixup.ptx");
    let valid = *VERIFIED.get_or_init(|| {
        let expected_mul = [
            0x5a, 0x56, 0xd8, 0xeb, 0x66, 0xf1, 0xf9, 0x8e, 0x3c, 0xb3, 0xab, 0x75, 0x18, 0x1e,
            0x0f, 0x26, 0x3e, 0x4d, 0x51, 0xc4, 0xe7, 0x1e, 0x27, 0xab, 0x2b, 0xc9, 0x9a, 0x1a,
            0x3b, 0x7c, 0x01, 0xcb,
        ];
        let expected_quant = [
            0xbe, 0x3b, 0x9f, 0x55, 0xff, 0x60, 0x69, 0xde, 0x50, 0x52, 0xc8, 0x3e, 0xf2, 0x2d,
            0xa8, 0xfe, 0x88, 0xcd, 0x65, 0xe3, 0xe4, 0xfb, 0x1b, 0x13, 0xa7, 0xf9, 0x3d, 0xd1,
            0x4f, 0x69, 0x9c, 0x1b,
        ];
        let expected_fixup = [
            0x32, 0xa0, 0xc8, 0xc5, 0x45, 0x8b, 0xce, 0x5f, 0x2e, 0x07, 0xc7, 0x95, 0x7e, 0x39,
            0xaa, 0x97, 0xbe, 0xac, 0x8d, 0x79, 0xbf, 0xad, 0x4a, 0x95, 0x4c, 0x91, 0xdc, 0xe3,
            0x97, 0xa4, 0x79, 0x71,
        ];
        let expected_adaptive = [
            0x0c, 0x7f, 0xa1, 0x08, 0x28, 0x02, 0x0b, 0x9e, 0xc8, 0x9b, 0x8b, 0x2f, 0xe5, 0x85,
            0x50, 0x2c, 0x84, 0x89, 0xbe, 0x92, 0xf1, 0xf8, 0x25, 0x18, 0x7d, 0x4c, 0x6b, 0x90,
            0xf1, 0x06, 0x49, 0x48,
        ];
        let expected_adaptive_fixup = [
            0xe8, 0x14, 0xd7, 0x50, 0x21, 0xa7, 0x3c, 0x38, 0x31, 0x02, 0x3d, 0x29, 0x81, 0x84,
            0x72, 0x23, 0x2d, 0xb4, 0x47, 0x29, 0x21, 0x3d, 0xf1, 0x0d, 0x60, 0xc4, 0x78, 0x63,
            0xaa, 0x47, 0x72, 0x78,
        ];
        [
            (MUL, 955353, expected_mul),
            (QUANT, 102238, expected_quant),
            (FIXUP, 183343, expected_fixup),
            (ADAPTIVE, 3249626, expected_adaptive),
            (ADAPTIVE_FIXUP, 445571, expected_adaptive_fixup),
        ]
        .into_iter()
        .all(|(b, len, hash)| {
            b.len() == len
                && b.last() == Some(&0)
                && b[..b.len() - 1].is_ascii()
                && !b[..b.len() - 1].contains(&0)
                && crate::qwen_ffi::sha256(&b[..b.len() - 1]) == hash
        })
    });
    if !valid {
        return Err(Error::InvalidDriverValue("MMQ immutable artifact"));
    }
    match kind {
        0 => Ok(MUL),
        1 => Ok(QUANT),
        2 => Ok(FIXUP),
        3 => Ok(ADAPTIVE),
        4 => Ok(ADAPTIVE_FIXUP),
        _ => Err(Error::InvalidProjectionShape),
    }
}
// ROOT replaces these None pins only with actual compiled, read-back PTX.
// The marker files have no entry and cannot be admitted as executable artifacts.
const ORIGINAL_FORMATS_MUL_PIN: Option<(usize, [u8; 32])> = Some((
    2072449,
    [
        41, 217, 45, 234, 20, 9, 149, 134, 197, 124, 151, 10, 54, 70, 167, 142, 99, 26, 73, 154,
        113, 87, 213, 106, 160, 226, 10, 193, 224, 180, 1, 54,
    ],
));
const ORIGINAL_FORMATS_FIXUP_PIN: Option<(usize, [u8; 32])> = Some((
    309893,
    [
        166, 106, 133, 108, 228, 151, 130, 32, 187, 176, 18, 87, 243, 52, 228, 72, 70, 206, 179,
        77, 93, 195, 6, 223, 190, 186, 149, 101, 126, 5, 11, 243,
    ],
));
fn original_formats_asset(kind: u32) -> Result<&'static [u8]> {
    let (b, pin): (&[u8], _) = match kind {
        5 => (
            include_bytes!("mmq-original-formats.ptx"),
            ORIGINAL_FORMATS_MUL_PIN,
        ),
        6 => (
            include_bytes!("mmq-original-formats-fixup.ptx"),
            ORIGINAL_FORMATS_FIXUP_PIN,
        ),
        _ => return Err(Error::InvalidProjectionShape),
    };
    let (len, sha) = pin.ok_or(Error::InvalidDriverValue("MMQ Original formats unsealed"))?;
    if b.len() != len
        || b.last() != Some(&0)
        || !b[..b.len() - 1].is_ascii()
        || b[..b.len() - 1].contains(&0)
        || crate::qwen_ffi::sha256(&b[..b.len() - 1]) != sha
    {
        return Err(Error::InvalidDriverValue("MMQ Original formats artifact"));
    }
    Ok(b)
}
type MmqObservation = (Box<[f32]>, Box<[u8]>);
fn bytes(size: usize) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    b.try_reserve_exact(size)
        .map_err(|_| Error::HostAllocation)?;
    b.resize(size, 0);
    Ok(b)
}
fn finite_f32(b: &[u8]) -> bool {
    b.as_chunks::<4>()
        .0
        .iter()
        .all(|v| f32::from_le_bytes(*v).is_finite())
}

/// Owns five immutable modules borrowing one live Context. Explicitly experimental.
pub struct MmqExperiment<'ctx> {
    context: &'ctx Context<'ctx>,
    modules: [Option<ffi::ModuleHandle>; 5],
    functions: Option<TileFunctions>,
    fixups: Option<TileFunctions>,
    quantizer: Option<ffi::FunctionHandle>,
    sms: u32,
    original_modules: [Option<ffi::ModuleHandle>; 2],
    original_functions: Option<[[ffi::FunctionHandle; 7]; 2]>,
    original_fixups: Option<[[ffi::FunctionHandle; 7]; 2]>,
}
/// Exact whole padded weights, constructed only by a checked byte-copy producer.
pub struct MmqWeights<'ctx> {
    context: &'ctx Context<'ctx>,
    format: MmqFormat,
    buffer: Option<DeviceBuffer<'ctx>>,
}
impl Context<'_> {
    pub fn mmq_experiment(&self) -> Result<MmqExperiment<'_>> {
        MmqExperiment::new(self)
    }
}
impl Context<'_> {
    /// Closed Gate/Up/Down upload. All three immutable owners become usable
    /// only after the attempted copies share one confirmed completion fence.
    pub fn mmq_weight_triplet(
        &self,
        formats: [MmqFormat; 3],
        raw: [&[u8]; 3],
    ) -> Result<[MmqWeights<'_>; 3]> {
        if self.is_poisoned() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !formats[..2]
            .iter()
            .all(|format| matches!(format, MmqFormat::Iq3XxsGateUp | MmqFormat::Iq2SGateUp))
            || !matches!(formats[2], MmqFormat::Iq4NlDown | MmqFormat::Q2Down)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let layouts = [
            formats[0].layout(1)?,
            formats[1].layout(1)?,
            formats[2].layout(1)?,
        ];
        let mut charge = 0usize;
        // Validate every source before allocating staging or entering CUDA.
        for (source, layout) in raw.iter().zip(layouts) {
            if source.len() != layout.raw_weight {
                return Err(Error::InvalidProjectionShape);
            }
            if source
                .chunks_exact(layout.block_bytes)
                .any(|block| u16::from_le_bytes([block[0], block[1]]) & 0x7c00 == 0x7c00)
            {
                return Err(Error::InvalidQ8Activation);
            }
            charge = charge
                .checked_add(layout.weight)
                .ok_or(Error::BudgetExceeded)?;
        }
        if self
            .allocated
            .get()
            .checked_add(charge)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        let mut staging = [
            bytes(layouts[0].weight)?,
            bytes(layouts[1].weight)?,
            bytes(layouts[2].weight)?,
        ];
        for (padded, source) in staging.iter_mut().zip(raw) {
            padded[..source.len()].copy_from_slice(source);
        }
        let mut buffers: [Option<DeviceBuffer<'_>>; 3] = std::array::from_fn(|_| None);
        for (slot, layout) in layouts.iter().enumerate() {
            match self.allocate(layout.weight) {
                Ok(buffer) => buffers[slot] = Some(buffer),
                Err(primary) => return combine(Err(primary), release_triplet(self, buffers)),
            }
        }
        let operation = (|| {
            let handles = [
                buffers[0]
                    .as_ref()
                    .and_then(|b| b.handle)
                    .ok_or(Error::ContextPoisoned)?,
                buffers[1]
                    .as_ref()
                    .and_then(|b| b.handle)
                    .ok_or(Error::ContextPoisoned)?,
                buffers[2]
                    .as_ref()
                    .and_then(|b| b.handle)
                    .ok_or(Error::ContextPoisoned)?,
            ];
            let guard = self.enter()?;
            let mut copy = Ok(());
            for (handle, padded) in handles.into_iter().zip(&staging) {
                copy = self.driver.api.copy_from(handle, padded);
                if copy.is_err() {
                    break;
                }
            }
            // Drain every attempted copy, including reported command errors.
            let sync = self.driver.api.synchronize();
            let restored = guard.finish();
            if sync.is_err() || restored.is_err() {
                self.poisoned.set(true);
                // Even successful synchronous-looking H2D calls are not a
                // lifetime certificate after failed completion/restoration.
                std::mem::forget(std::mem::take(&mut staging));
            }
            combine(combine(copy, sync), restored)
        })();
        if let Err(primary) = operation {
            // Poisoned release retains uncertain native allocations/charges;
            // completed failures attempt every owner, never publish a prefix.
            return combine(Err(primary), release_triplet(self, buffers));
        }
        let [Some(gate), Some(up), Some(down)] = buffers else {
            unreachable!("all triplet allocations completed before upload")
        };
        Ok([
            MmqWeights {
                context: self,
                format: formats[0],
                buffer: Some(gate),
            },
            MmqWeights {
                context: self,
                format: formats[1],
                buffer: Some(up),
            },
            MmqWeights {
                context: self,
                format: formats[2],
                buffer: Some(down),
            },
        ])
    }

    /// Byte transport from three actual immutable raw GPU owners into three
    /// genuine padded MMQ owners. This is not a source/finite certificate:
    /// the runtime retains and authenticates its binding/source/role loans.
    pub fn mmq_weight_triplet_from_device(
        &self,
        formats: [MmqFormat; 3],
        raw: [&DeviceBuffer<'_>; 3],
    ) -> Result<[MmqWeights<'_>; 3]> {
        if self.is_poisoned() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        if !formats[..2].iter().all(|format| {
            matches!(
                format,
                MmqFormat::Iq3XxsGateUp
                    | MmqFormat::Iq2SGateUp
                    | MmqFormat::Iq3SGateUp
                    | MmqFormat::Iq4XsGateUp
                    | MmqFormat::Iq4NlGateUp
            )
        }) || !matches!(formats[2], MmqFormat::Iq4NlDown | MmqFormat::Q2Down)
        {
            return Err(Error::InvalidProjectionShape);
        }
        let layouts = [
            formats[0].layout(1)?,
            formats[1].layout(1)?,
            formats[2].layout(1)?,
        ];
        let sources = [
            raw[0].handle.ok_or(Error::ContextPoisoned)?,
            raw[1].handle.ok_or(Error::ContextPoisoned)?,
            raw[2].handle.ok_or(Error::ContextPoisoned)?,
        ];
        let mut charge = 0usize;
        for i in 0..3 {
            if !std::ptr::eq(self, raw[i].context) {
                return Err(Error::ContextMismatch);
            }
            if raw[i].bytes != layouts[i].raw_weight {
                return Err(Error::InvalidProjectionShape);
            }
            let alignment = if formats[i] == MmqFormat::Iq4XsGateUp {
                4
            } else {
                2
            };
            sources[i].validate_projection_extent(raw[i].bytes, alignment)?;
            for j in 0..i {
                if sources[i].overlaps(raw[i].bytes, sources[j], raw[j].bytes) {
                    return Err(Error::OutputAliasesInput);
                }
            }
            charge = charge
                .checked_add(layouts[i].weight)
                .ok_or(Error::BudgetExceeded)?;
        }
        if self
            .allocated
            .get()
            .checked_add(charge)
            .is_none_or(|n| n > self.budget)
        {
            return Err(Error::BudgetExceeded);
        }
        // Only the literal over-read tails have host staging; no raw GPU weight
        // is read back or presented as borrowed padded/ready weights.
        let mut tails = [
            bytes(layouts[0].weight - layouts[0].raw_weight)?,
            bytes(layouts[1].weight - layouts[1].raw_weight)?,
            bytes(layouts[2].weight - layouts[2].raw_weight)?,
        ];
        let mut buffers: [Option<DeviceBuffer<'_>>; 3] = std::array::from_fn(|_| None);
        for i in 0..3 {
            match self.allocate(layouts[i].weight) {
                Ok(buffer) => buffers[i] = Some(buffer),
                Err(primary) => return combine(Err(primary), release_triplet(self, buffers)),
            }
        }
        let operation = (|| {
            let targets = [
                buffers[0]
                    .as_ref()
                    .and_then(|b| b.handle)
                    .ok_or(Error::ContextPoisoned)?,
                buffers[1]
                    .as_ref()
                    .and_then(|b| b.handle)
                    .ok_or(Error::ContextPoisoned)?,
                buffers[2]
                    .as_ref()
                    .and_then(|b| b.handle)
                    .ok_or(Error::ContextPoisoned)?,
            ];
            let all = [
                (sources[0], raw[0].bytes),
                (sources[1], raw[1].bytes),
                (sources[2], raw[2].bytes),
                (targets[0], layouts[0].weight),
                (targets[1], layouts[1].weight),
                (targets[2], layouts[2].weight),
            ];
            for i in 3..6 {
                all[i].0.validate_projection_extent(all[i].1, 4)?;
                for j in 0..i {
                    if all[i].0.overlaps(all[i].1, all[j].0, all[j].1) {
                        return Err(Error::OutputAliasesInput);
                    }
                }
            }
            let mut tail_handles = [None; 3];
            for i in 0..3 {
                if !tails[i].is_empty() {
                    tail_handles[i] = Some(targets[i].checked_subspan(
                        layouts[i].weight,
                        layouts[i].raw_weight,
                        tails[i].len(),
                    )?);
                }
            }
            let guard = self.enter()?;
            let mut copy = Ok(());
            for i in 0..3 {
                if let Some(tail) = tail_handles[i] {
                    copy = self.driver.api.copy_from(tail, &tails[i]);
                    if copy.is_err() {
                        break;
                    }
                }
                copy = self
                    .driver
                    .api
                    .copy_mmq_weight(targets[i], sources[i], raw[i].bytes);
                if copy.is_err() {
                    break;
                }
            }
            let sync = self.driver.api.synchronize();
            let pop = guard.finish();
            if copy.is_err() || sync.is_err() || pop.is_err() {
                self.poisoned.set(true);
            }
            if sync.is_err() || pop.is_err() {
                std::mem::forget(std::mem::take(&mut tails));
            }
            combine(combine(copy, sync), pop)
        })();
        if let Err(primary) = operation {
            return combine(Err(primary), release_triplet(self, buffers));
        }
        let [Some(gate), Some(up), Some(down)] = buffers else {
            unreachable!("all padded triplet allocations complete before any copy")
        };
        Ok([
            MmqWeights {
                context: self,
                format: formats[0],
                buffer: Some(gate),
            },
            MmqWeights {
                context: self,
                format: formats[1],
                buffer: Some(up),
            },
            MmqWeights {
                context: self,
                format: formats[2],
                buffer: Some(down),
            },
        ])
    }

    /// Closed owned cold Gate/Up upload; no tail padding, no module loading.
    /// The caller still authenticates source, binding and current role separately.
    pub fn mmq_weights_owned_gate_up(
        &self,
        shape: ProjectionSpec,
        kind: MmqFormat,
        raw: Vec<u8>,
    ) -> Result<MmqWeights<'_>> {
        if self.is_poisoned() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let format = match kind {
            MmqFormat::Iq3XxsGateUp => RoutedFormat::IQ3_XXS,
            MmqFormat::Iq2SGateUp => RoutedFormat::IQ2_S,
            _ => return Err(Error::UnsupportedProjection),
        };
        let l = kind.layout(1)?;
        if shape
            != (ProjectionSpec {
                kind: ProjectionKind::Routed(format),
                rows: 640,
                columns: 2560,
            })
            || l.weight != l.raw_weight
            || raw.len() != l.raw_weight
        {
            return Err(Error::InvalidProjectionShape);
        }
        if raw
            .chunks_exact(l.block_bytes)
            .any(|block| u16::from_le_bytes([block[0], block[1]]) & 0x7c00 == 0x7c00)
        {
            return Err(Error::InvalidQ8Activation);
        }
        let mut b = self.allocate(l.weight)?;
        if let Err(error) = b.copy_from_owned(raw) {
            self.poisoned.set(true);
            let cleanup = b.release();
            if cleanup.is_err() {
                self.poisoned.set(true);
            }
            return combine(Err(error), cleanup);
        }
        Ok(MmqWeights {
            context: self,
            format: kind,
            buffer: Some(b),
        })
    }

    /// One producer-owned padded native/MMQ matrix. No experimental modules are loaded.
    pub fn mmq_weights(&self, format: MmqFormat, raw: &[u8]) -> Result<MmqWeights<'_>> {
        if self.is_poisoned() || self.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let l = format.layout(1)?;
        if raw.len() != l.raw_weight {
            return Err(Error::InvalidProjectionShape);
        }
        if raw
            .chunks_exact(l.block_bytes)
            .any(|block| u16::from_le_bytes([block[0], block[1]]) & 0x7c00 == 0x7c00)
        {
            return Err(Error::InvalidQ8Activation);
        }
        let mut padded = bytes(l.weight)?;
        padded[..raw.len()].copy_from_slice(raw);
        let mut b = self.allocate(l.weight)?;
        if let Err(error) = b.copy_from(&padded) {
            self.poisoned.set(true);
            let cleanup = b.release();
            if cleanup.is_err() {
                self.poisoned.set(true);
            }
            return combine(Err(error), cleanup);
        }
        Ok(MmqWeights {
            context: self,
            format,
            buffer: Some(b),
        })
    }
}
fn release_triplet(context: &Context<'_>, buffers: [Option<DeviceBuffer<'_>>; 3]) -> Result<()> {
    let mut first = Ok(());
    for buffer in buffers.into_iter().rev().flatten() {
        let result = buffer.release();
        if first.is_ok() {
            first = result;
        }
    }
    if first.is_err() {
        context.poisoned.set(true);
    }
    first
}
impl<'ctx> MmqExperiment<'ctx> {
    fn new(context: &'ctx Context<'ctx>) -> Result<Self> {
        if context.is_poisoned() {
            return Err(Error::ContextPoisoned);
        }
        let mut owner = Self {
            context,
            modules: [None, None, None, None, None],
            functions: None,
            fixups: None,
            quantizer: None,
            sms: 0,
            original_modules: [None, None],
            original_functions: None,
            original_fixups: None,
        };
        let guard = context.enter()?;
        crate::arch_ptx::latch_stream_k_policy();
        let result = (|| {
            owner.sms = context.driver.api.mmq_capabilities()?;
            owner.modules[0] = Some(context.driver.api.load_mmq(0)?);
            owner.modules[1] = Some(context.driver.api.load_mmq(1)?);
            owner.modules[2] = Some(context.driver.api.load_mmq(2)?);
            owner.modules[3] = Some(context.driver.api.load_mmq(3)?);
            owner.modules[4] = Some(context.driver.api.load_mmq(4)?);
            let mut fixups = Vec::new();
            fixups
                .try_reserve_exact(28)
                .map_err(|_| Error::HostAllocation)?;
            let mut functions = Vec::new();
            functions
                .try_reserve_exact(28)
                .map_err(|_| Error::HostAllocation)?;
            for format in [
                MmqFormat::Iq3XxsGateUp,
                MmqFormat::Iq2SGateUp,
                MmqFormat::Iq4NlDown,
                MmqFormat::Q2Down,
            ] {
                for tile in Tile::ALL {
                    let module = if tile == Tile::J64 { 0 } else { 3 };
                    let fixup_module = if tile == Tile::J64 { 2 } else { 4 };
                    let f = context.driver.api.mmq_function(
                        owner.modules[module].ok_or(Error::ContextPoisoned)?,
                        Some((format, tile)),
                        false,
                    )?;
                    let mut l = format.layout(1)?;
                    l.tile = tile;
                    let j = tile.width();
                    let stride = if format == MmqFormat::Iq2SGateUp {
                        84
                    } else {
                        76
                    };
                    l.shared = 128 * stride * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024;
                    context.driver.api.mmq_shared(f, l.shared)?;
                    functions.push(f);
                    fixups.push(context.driver.api.mmq_function(
                        owner.modules[fixup_module].ok_or(Error::ContextPoisoned)?,
                        Some((format, tile)),
                        true,
                    )?);
                }
            }
            let functions: [ffi::FunctionHandle; 28] = functions
                .try_into()
                .map_err(|_| Error::InvalidProjectionShape)?;
            let fixups: [ffi::FunctionHandle; 28] = fixups
                .try_into()
                .map_err(|_| Error::InvalidProjectionShape)?;
            owner.functions = Some(std::array::from_fn(|f| {
                std::array::from_fn(|j| functions[f * 7 + j])
            }));
            owner.fixups = Some(std::array::from_fn(|f| {
                std::array::from_fn(|j| fixups[f * 7 + j])
            }));

            owner.quantizer = Some(context.driver.api.mmq_function(
                owner.modules[1].ok_or(Error::ContextPoisoned)?,
                None,
                false,
            )?);
            Ok(())
        })();
        let result = combine(result, guard.finish());
        if let Err(error) = result {
            return combine(Err(error), owner.close());
        }
        Ok(owner)
    }
    fn enable_original_formats(&mut self) -> Result<()> {
        self.check()?;
        if self.original_modules.iter().any(Option::is_some) {
            return Err(Error::InvalidProjectionShape);
        }
        original_formats_asset(5)?;
        original_formats_asset(6)?;
        let guard = self.context.enter()?;
        let result = (|| {
            self.original_modules[0] = Some(self.context.driver.api.load_mmq(5)?);
            self.original_modules[1] = Some(self.context.driver.api.load_mmq(6)?);
            let mut functions = Vec::new();
            let mut fixups = Vec::new();
            functions
                .try_reserve_exact(14)
                .map_err(|_| Error::HostAllocation)?;
            fixups
                .try_reserve_exact(14)
                .map_err(|_| Error::HostAllocation)?;
            for format in [MmqFormat::Iq3SGateUp, MmqFormat::Iq4XsGateUp] {
                for tile in Tile::ALL {
                    let f = self.context.driver.api.mmq_function(
                        self.original_modules[0].ok_or(Error::ContextPoisoned)?,
                        Some((format, tile)),
                        false,
                    )?;
                    let l = format.adaptive_layout(tile.width(), MmqProfile::OriginalAdaptive)?;
                    self.context.driver.api.mmq_shared(f, l.shared)?;
                    functions.push(f);
                    fixups.push(self.context.driver.api.mmq_function(
                        self.original_modules[1].ok_or(Error::ContextPoisoned)?,
                        Some((format, tile)),
                        true,
                    )?);
                }
            }
            let functions: [ffi::FunctionHandle; 14] = functions
                .try_into()
                .map_err(|_| Error::InvalidProjectionShape)?;
            let fixups: [ffi::FunctionHandle; 14] = fixups
                .try_into()
                .map_err(|_| Error::InvalidProjectionShape)?;
            self.original_functions = Some(std::array::from_fn(|i| {
                std::array::from_fn(|j| functions[i * 7 + j])
            }));
            self.original_fixups = Some(std::array::from_fn(|i| {
                std::array::from_fn(|j| fixups[i * 7 + j])
            }));
            Ok(())
        })();
        combine(result, guard.finish())
    }
    fn function(&self, format: MmqFormat, tile: Tile, fixup: bool) -> Result<ffi::FunctionHandle> {
        self.check()?;
        if format.index() < 4 {
            let table = if fixup { self.fixups } else { self.functions };
            Ok(table.ok_or(Error::ContextPoisoned)?[format.index()][tile.index()])
        } else {
            let table = if fixup {
                self.original_fixups
            } else {
                self.original_functions
            };
            Ok(table.ok_or(Error::UnsupportedProjection)?[format.index() - 4][tile.index()])
        }
    }
    pub fn weights(&self, format: MmqFormat, raw: &[u8]) -> Result<MmqWeights<'ctx>> {
        self.check()?;
        self.context.mmq_weights(format, raw)
    }
    fn check(&self) -> Result<()> {
        if self.context.is_poisoned()
            || self.functions.is_none()
            || self.fixups.is_none()
            || self.quantizer.is_none()
            || self.modules.iter().any(Option::is_none)
        {
            Err(Error::ContextPoisoned)
        } else {
            Ok(())
        }
    }
    fn release_buffer(&self, b: DeviceBuffer<'_>) -> Result<()> {
        let r = b.release();
        if r.is_err() {
            self.context.poisoned.set(true)
        }
        r
    }
    /// Original D4 quantizer then original int8 MMA. Full finite readbacks retained.
    pub fn project(
        &self,
        profile: MmqProfile,
        weights: &MmqWeights<'_>,
        input: &DeviceBuffer<'_>,
        tokens: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<Box<[f32]>> {
        let (values, packed) = self.project_observed(profile, weights, input, tokens, output)?;
        drop(packed);
        Ok(values)
    }
    fn project_observed(
        &self,
        profile: MmqProfile,
        weights: &MmqWeights<'_>,
        input: &DeviceBuffer<'_>,
        tokens: u32,
        output: &mut DeviceBuffer<'_>,
    ) -> Result<MmqObservation> {
        self.check()?;
        let l = weights.format.adaptive_layout(tokens, profile)?;
        let w = weights.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, weights.context)
            || !std::ptr::eq(self.context, w.context)
            || !std::ptr::eq(self.context, input.context)
            || !std::ptr::eq(self.context, output.context)
        {
            return Err(Error::ContextMismatch);
        }
        if w.bytes != l.weight || input.bytes != l.input || output.bytes != l.output {
            return Err(Error::InvalidProjectionShape);
        }
        let wh = w.handle.ok_or(Error::ContextPoisoned)?;
        let ih = input.handle.ok_or(Error::ContextPoisoned)?;
        let oh = output.handle.ok_or(Error::ContextPoisoned)?;
        wh.validate_projection_extent(l.weight, 2)?;
        ih.validate_projection_extent(l.input, 16)?;
        oh.validate_projection_extent(l.output, 4)?;
        if wh.overlaps(l.weight, ih, l.input)
            || oh.overlaps(l.output, wh, l.weight)
            || oh.overlaps(l.output, ih, l.input)
        {
            return Err(Error::OutputAliasesInput);
        }
        let mut host = bytes(l.input)?;
        if let Err(e) = input.copy_to(&mut host) {
            self.context.poisoned.set(true);
            return Err(e);
        }
        if !finite_f32(&host) {
            return Err(Error::InvalidQ8Activation);
        }
        let tiles = l.rows / 128;
        let efficiency = 100 * tiles / (self.sms * tiles.div_ceil(self.sms));
        let grid = match profile {
            MmqProfile::CompleteTiles => tiles,
            MmqProfile::OriginalStreamK | MmqProfile::OriginalAdaptive if efficiency >= 90 || crate::arch_ptx::stream_k_off() => tiles,
            MmqProfile::OriginalStreamK | MmqProfile::OriginalAdaptive => self.sms,
        };
        let fixup = tiles % grid != 0;
        let mut temporary = None;
        let mut packed = self.context.allocate(l.packed)?;
        let result = (|| {
            let zeros = bytes(l.packed)?;
            packed.copy_from(&zeros)?;
            let ph = packed.handle.ok_or(Error::ContextPoisoned)?;
            ph.validate_projection_extent(l.packed, 16)?;
            if [(wh, l.weight), (ih, l.input), (oh, l.output)]
                .into_iter()
                .any(|(h, n)| ph.overlaps(l.packed, h, n))
            {
                return Err(Error::OutputAliasesInput);
            }
            let mut quant = ffi::MmqQuantArguments::new(ih, ph, l);
            let guard = self.context.enter()?;
            let launch = self.context.driver.api.quantize_mmq(
                self.quantizer.ok_or(Error::ContextPoisoned)?,
                l,
                &mut quant,
            );
            if launch.is_err() {
                self.context.poisoned.set(true)
            }
            self.context.complete_launch(launch, quant, guard)?;
            let mut q = bytes(l.packed)?;
            packed.copy_to(&mut q)?;
            if q[l.payload..].iter().any(|b| *b != 0)
                || q[..l.payload]
                    .as_chunks::<144>()
                    .0
                    .iter()
                    .any(|block| !finite_f32(&block[..16]))
            {
                return Err(Error::InvalidQ8Activation);
            }
            if fixup {
                let extent = (grid as usize)
                    .checked_mul(l.tile.width() as usize * 128 * 4)
                    .ok_or(Error::InvalidProjectionShape)?;
                let b = self.context.allocate(extent)?;
                temporary = Some(b);
                let b = temporary.as_mut().ok_or(Error::ContextPoisoned)?;
                b.copy_from(&bytes(extent)?)?;
                let th = b.handle.ok_or(Error::ContextPoisoned)?;
                th.validate_projection_extent(extent, 4)?;
                if [
                    (wh, l.weight),
                    (ih, l.input),
                    (oh, l.output),
                    (ph, l.packed),
                ]
                .into_iter()
                .any(|(h, n)| th.overlaps(extent, h, n))
                {
                    return Err(Error::OutputAliasesInput);
                }
            }
            let th = temporary.as_ref().and_then(|b| b.handle);
            let mut args = ffi::MmqArguments::new(wh, ph, oh, th, l);
            let guard = self.context.enter()?;
            let f = self.function(weights.format, l.tile, false)?;
            let launch = self.context.driver.api.project_mmq(f, l, grid, &mut args);
            if launch.is_err() {
                self.context.poisoned.set(true)
            }
            self.context.complete_launch(launch, args, guard)?;
            if let Some(th) = th {
                let mut args = ffi::MmqFixupArguments::new(oh, th, l);
                let guard = self.context.enter()?;
                let f = self.function(weights.format, l.tile, true)?;
                let launch = self.context.driver.api.fixup_mmq(f, grid, &mut args);
                if launch.is_err() {
                    self.context.poisoned.set(true)
                }
                self.context.complete_launch(launch, args, guard)?;
            }
            let mut out = bytes(l.output)?;
            output.copy_to(&mut out)?;
            if !finite_f32(&out) {
                return Err(Error::InvalidQ8Activation);
            }
            let mut values = Vec::new();
            values
                .try_reserve_exact(out.len() / 4)
                .map_err(|_| Error::HostAllocation)?;
            values.extend(
                out.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|v| f32::from_le_bytes(*v)),
            );
            Ok((values.into_boxed_slice(), q.into_boxed_slice()))
        })();
        if matches!(
            &result,
            Err(Error::Driver { .. }) | Err(Error::Multiple { .. }) | Err(Error::UnexpectedContext)
        ) {
            self.context.poisoned.set(true)
        }
        let cleanup = temporary.map_or(Ok(()), |b| self.release_buffer(b));
        combine(result, combine(cleanup, self.release_buffer(packed)))
    }
    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        self.functions = None;
        self.fixups = None;
        self.quantizer = None;
        self.original_functions = None;
        self.original_fixups = None;
        let mut result = Ok(());
        for module in self
            .modules
            .iter_mut()
            .chain(self.original_modules.iter_mut())
        {
            if let Some(m) = module.take() {
                let step = match self.context.enter() {
                    Ok(guard) => combine(self.context.driver.api.unload(m), guard.finish()),
                    Err(error) => Err(error),
                };
                if step.is_err() {
                    self.context.poisoned.set(true)
                }
                result = combine(result, step);
            }
        }
        result
    }
}
impl Drop for MmqExperiment<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}
impl<'ctx> MmqWeights<'ctx> {
    pub fn allocated_bytes(&self) -> usize {
        self.buffer.as_ref().map_or(0, |b| b.bytes)
    }
    pub(crate) fn native_buffer(&self) -> Result<&DeviceBuffer<'ctx>> {
        if self.context.is_poisoned() || self.context.handle.is_none() {
            return Err(Error::ContextPoisoned);
        }
        let b = self.buffer.as_ref().ok_or(Error::ContextPoisoned)?;
        if !std::ptr::eq(self.context, b.context) {
            return Err(Error::ContextMismatch);
        }
        if b.bytes != self.native_layout()?.weight || b.handle.is_none() {
            return Err(Error::InvalidProjectionShape);
        }
        Ok(b)
    }
    pub(crate) fn native_layout(&self) -> Result<Layout> {
        self.format.layout(1)
    }
    pub(crate) fn native_spec(&self) -> ProjectionSpec {
        let (format, rows, columns) = match self.format {
            MmqFormat::Iq3XxsGateUp => (RoutedFormat::IQ3_XXS, 640, 2560),
            MmqFormat::Iq2SGateUp => (RoutedFormat::IQ2_S, 640, 2560),
            MmqFormat::Iq4NlDown => (RoutedFormat::IQ4_NL, 2560, 640),
            MmqFormat::Q2Down => (RoutedFormat::Q2_0, 2560, 640),
            MmqFormat::Iq3SGateUp => (RoutedFormat::IQ3_S, 640, 2560),
            MmqFormat::Iq4XsGateUp => (RoutedFormat::IQ4_XS, 640, 2560),
            MmqFormat::Iq4NlGateUp => (RoutedFormat::IQ4_NL, 640, 2560),
        };
        ProjectionSpec {
            kind: ProjectionKind::Routed(format),
            rows,
            columns,
        }
    }
    fn native_format(&self) -> RoutedFormat {
        match self.native_spec().kind {
            ProjectionKind::Routed(r) => r,
            _ => unreachable!(),
        }
    }
    pub fn native_q8_1(&self, input: &DeviceBuffer<'_>, out: &mut DeviceBuffer<'_>) -> Result<()> {
        self.context
            .project_q8_1_weight(NativeWeights::Dual(self), input, out, self.native_spec())
    }
    pub fn native_gate_up_prepared(
        &self,
        prepared: &RoutedGateUpQ8<'_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.context.project_routed_gate_up_prepared_weight(
            NativeWeights::Dual(self),
            prepared,
            out,
            self.native_format(),
        )
    }
    pub fn native_gate_up_columns(
        &self,
        prepared: &[&RoutedGateUpQ8<'_>],
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.context.project_routed_gate_up_columns_weight(
            NativeWeights::Dual(self),
            prepared,
            out,
            self.native_format(),
        )
    }
    pub fn native_down_columns(
        &self,
        hidden: &DeviceBuffer<'_>,
        tokens: u32,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        self.context.project_routed_down_columns_weight(
            NativeWeights::Dual(self),
            hidden,
            out,
            tokens as usize,
            self.native_format(),
        )
    }

    /// Real private Dual weight admission against one exact borrowed column loan.
    pub fn native_gate_up_columns_loan(
        &self,
        loan: &mut RoutedColumnsLoan<'_, '_, '_, '_>,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        loan.gate_up_weight(NativeWeights::Dual(self), out, self.native_format())
    }

    /// Explicit fixed transport workspace; original native API remains unchanged.
    pub fn native_gate_up_columns_in(
        &self,
        workspace: &mut RoutedGroupWorkspace<'_>,
        prepared: &[&RoutedGateUpQ8<'_>],
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        workspace.gate_up_weight(
            NativeWeights::Dual(self),
            prepared,
            out,
            self.native_format(),
        )
    }
    pub fn native_down_columns_in(
        &self,
        workspace: &mut RoutedGroupWorkspace<'_>,
        hidden: &DeviceBuffer<'_>,
        tokens: u32,
        out: &mut DeviceBuffer<'_>,
    ) -> Result<()> {
        workspace.down_weight(
            NativeWeights::Dual(self),
            hidden,
            out,
            tokens as usize,
            self.native_format(),
        )
    }

    pub fn close(mut self) -> Result<()> {
        self.close_inner()
    }
    fn close_inner(&mut self) -> Result<()> {
        if let Some(b) = self.buffer.take() {
            let r = b.release();
            if r.is_err() {
                self.context.poisoned.set(true)
            }
            r
        } else {
            Ok(())
        }
    }
}
impl Drop for MmqWeights<'_> {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[path = "mmq_numeric_gpu.rs"]
mod mmq_numeric_gpu_tests;

#[path = "mmq_resident.rs"]
pub(crate) mod resident;

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
mod triplet_upload_installed {
    use super::*;

    fn packed(format: MmqFormat, negative_zero: bool, salt: usize) -> Result<Vec<u8>> {
        let layout = format.layout(1)?;
        let mut raw = bytes(layout.raw_weight)?;
        for (index, block) in raw.chunks_exact_mut(layout.block_bytes).enumerate() {
            for (offset, value) in block.iter_mut().enumerate().skip(2) {
                *value = (index
                    .wrapping_mul(17)
                    .wrapping_add(offset * 29)
                    .wrapping_add(salt)
                    & 255) as u8;
            }
            let scale = if negative_zero && index % 3 == 0 {
                0x8000u16
            } else {
                0x1c00
            };
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        Ok(raw)
    }
    fn read(owner: &MmqWeights<'_>) -> Result<Vec<u8>> {
        let mut out = bytes(owner.allocated_bytes())?;
        owner.native_buffer()?.copy_to(&mut out)?;
        Ok(out)
    }
    fn close_all(owners: [MmqWeights<'_>; 3]) -> Result<()> {
        let mut result = Ok(());
        for owner in owners.into_iter().rev() {
            let closed = owner.close();
            if result.is_ok() {
                result = closed;
            }
        }
        result
    }

    #[test]
    #[ignore = "Root-only closed triplet upload transport proof"]
    fn original_three_uploads_first_triplet_exact_padding_refusals_cleanup() {
        assert_eq!(
            std::env::var("LELEKA_STRA172_RUN_MMQ_TRIPLET").as_deref(),
            Ok("yes")
        );
        let driver = Driver::load().expect("installed driver");
        let device = driver.device(0).expect("device0");
        let context = device
            .create_context(16 * 1024 * 1024)
            .expect("bounded context");
        let mut mismatch = false;
        let operation: Result<(usize, usize)> = (|| {
            let mut compared = 0;
            let mut guards = 0;
            for (formats, signed_zero) in [
                (
                    [
                        MmqFormat::Iq3XxsGateUp,
                        MmqFormat::Iq3XxsGateUp,
                        MmqFormat::Iq4NlDown,
                    ],
                    false,
                ),
                (
                    [
                        MmqFormat::Iq2SGateUp,
                        MmqFormat::Iq2SGateUp,
                        MmqFormat::Q2Down,
                    ],
                    true,
                ),
            ] {
                let sources = [
                    packed(formats[0], signed_zero, 0)?,
                    packed(formats[1], signed_zero, 83)?,
                    packed(formats[2], signed_zero, 167)?,
                ];
                let raw = [
                    sources[0].as_slice(),
                    sources[1].as_slice(),
                    sources[2].as_slice(),
                ];
                // The original independently completed producer runs FIRST.
                let mut original = Vec::new();
                original
                    .try_reserve_exact(3)
                    .map_err(|_| Error::HostAllocation)?;
                for (format, source) in formats.into_iter().zip(raw) {
                    original.push(context.mmq_weights(format, source)?);
                }
                let references = [
                    read(&original[0])?,
                    read(&original[1])?,
                    read(&original[2])?,
                ];
                let mut original_cleanup = Ok(());
                for owner in original.into_iter().rev() {
                    let closed = owner.close();
                    if original_cleanup.is_ok() {
                        original_cleanup = closed;
                    }
                }
                original_cleanup?;
                let candidate = context.mmq_weight_triplet(formats, raw)?;
                let comparison: Result<()> = (|| {
                    for (index, owner) in candidate.iter().enumerate() {
                        let actual = read(owner)?;
                        mismatch |= actual != references[index];
                        compared += actual.len();
                        // Independent extent expectation includes actual Down padding.
                        mismatch |= actual[..sources[index].len()] != sources[index];
                        mismatch |= actual[sources[index].len()..].iter().any(|b| *b != 0);
                    }
                    Ok(())
                })();
                let cleanup = close_all(candidate);
                combine(comparison, cleanup)?;
                let baseline = context.allocated_bytes();
                let mut late = sources[2].clone();
                let block = formats[2].layout(1)?.block_bytes;
                let last = late.len() - block;
                late[last..last + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
                mismatch |= !matches!(
                    context.mmq_weight_triplet(formats, [raw[0], raw[1], &late]),
                    Err(Error::InvalidQ8Activation)
                );
                mismatch |= context.allocated_bytes() != baseline;
                guards += 1;
                mismatch |= !matches!(
                    context
                        .mmq_weight_triplet(formats, [raw[0], raw[1], &raw[2][..raw[2].len() - 1]]),
                    Err(Error::InvalidProjectionShape)
                );
                mismatch |= context.allocated_bytes() != baseline;
                guards += 1;
                mismatch |= !matches!(
                    context.mmq_weight_triplet([formats[2], formats[1], formats[2]], raw),
                    Err(Error::InvalidProjectionShape)
                );
                mismatch |= context.allocated_bytes() != baseline;
                guards += 1;
                let charged: usize = formats
                    .into_iter()
                    .map(|f| f.layout(1).map(|l| l.weight))
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .sum();
                let small = device.create_context(charged - 1)?;
                mismatch |= !matches!(
                    small.mmq_weight_triplet(formats, raw),
                    Err(Error::BudgetExceeded)
                );
                let small_allocated = small.allocated_bytes();
                small.close()?;
                mismatch |= small_allocated != 0;
                guards += 1;
                // All prior source refusals must allow a genuine valid upload.
                close_all(context.mmq_weight_triplet(formats, raw)?)?;
            }
            Ok((compared, guards))
        })();
        let allocated = context.allocated_bytes();
        let closed = context.close();
        let (compared, guards) = combine(operation, closed).expect("closed transport proof");
        assert_eq!(allocated, 0);
        assert!(!mismatch, "padded bytes/refusal admission differ");
        assert_eq!(guards, 8);
        assert_eq!(compared, 3_686_724);
        println!(
            "MMQ_TRIPLET compared_bytes={compared} guards={guards} allocated={allocated} exact=true"
        );
    }
}

#[cfg(all(
    test,
    feature = "cuda-driver",
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
#[path = "owned_gate_up_upload_gpu.rs"]
mod owned_gate_up_upload_gpu;
