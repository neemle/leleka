//! Moved out of the parent module by STRA-338: impl Tile, impl MmqFormat.

#[allow(unused_imports)]
use super::*;

impl Tile {
    pub(super) const ALL: [Self; 7] = [Self::J8, Self::J16, Self::J24, Self::J32, Self::J40, Self::J48, Self::J64];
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
    pub(super) fn original(tokens: u32) -> Result<Self> {
        if !(1..=64).contains(&tokens) {
            return Err(Error::InvalidProjectionShape);
        }
        // All seven actual accepted configurations fit admitted shared capacity.
        // Original host stops at the first strictly improving one-column tile.
        Self::ALL.into_iter().find(|j| tokens <= j.width()).ok_or(Error::InvalidProjectionShape)
    }
}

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
        match (self, tile) {
            (Self::Iq3XxsGateUp, Tile::J8) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3XxsGateUp, Tile::J16) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3XxsGateUp, Tile::J24) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3XxsGateUp, Tile::J32) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3XxsGateUp, Tile::J40) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3XxsGateUp, Tile::J48) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3XxsGateUp, Tile::J64) => {
                c"_Z9mul_mat_qIL9ggml_type18ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq2SGateUp, Tile::J8) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq2SGateUp, Tile::J16) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq2SGateUp, Tile::J24) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq2SGateUp, Tile::J32) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq2SGateUp, Tile::J40) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq2SGateUp, Tile::J48) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq2SGateUp, Tile::J64) => {
                c"_Z9mul_mat_qIL9ggml_type22ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlDown, Tile::J8) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlDown, Tile::J16) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlDown, Tile::J24) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlDown, Tile::J32) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlDown, Tile::J40) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlDown, Tile::J48) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlDown, Tile::J64) => {
                c"_Z9mul_mat_qIL9ggml_type20ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Q2Down, Tile::J8) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Q2Down, Tile::J16) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Q2Down, Tile::J24) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Q2Down, Tile::J32) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Q2Down, Tile::J40) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Q2Down, Tile::J48) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Q2Down, Tile::J64) => {
                c"_Z9mul_mat_qIL9ggml_type42ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3SGateUp, Tile::J8) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3SGateUp, Tile::J16) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3SGateUp, Tile::J24) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3SGateUp, Tile::J32) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3SGateUp, Tile::J40) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3SGateUp, Tile::J48) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq3SGateUp, Tile::J64) => {
                c"_Z9mul_mat_qIL9ggml_type21ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4XsGateUp, Tile::J8) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4XsGateUp, Tile::J16) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4XsGateUp, Tile::J24) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4XsGateUp, Tile::J32) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4XsGateUp, Tile::J40) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4XsGateUp, Tile::J48) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4XsGateUp, Tile::J64) => {
                c"_Z9mul_mat_qIL9ggml_type23ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_"
            }
            (Self::Iq4NlGateUp, tile) => Self::Iq4NlDown.entry(tile),
        }
    }
    pub(crate) fn fixup_entry(self, tile: Tile) -> &'static CStr {
        match (self, tile) {
            (Self::Iq3XxsGateUp, Tile::J8) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3XxsGateUp, Tile::J16) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3XxsGateUp, Tile::J24) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3XxsGateUp, Tile::J32) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3XxsGateUp, Tile::J40) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3XxsGateUp, Tile::J48) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3XxsGateUp, Tile::J64) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq2SGateUp, Tile::J8) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq2SGateUp, Tile::J16) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq2SGateUp, Tile::J24) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq2SGateUp, Tile::J32) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq2SGateUp, Tile::J40) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq2SGateUp, Tile::J48) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq2SGateUp, Tile::J64) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlDown, Tile::J8) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlDown, Tile::J16) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlDown, Tile::J24) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlDown, Tile::J32) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlDown, Tile::J40) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlDown, Tile::J48) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlDown, Tile::J64) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Q2Down, Tile::J8) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Q2Down, Tile::J16) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Q2Down, Tile::J24) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Q2Down, Tile::J32) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Q2Down, Tile::J40) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Q2Down, Tile::J48) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Q2Down, Tile::J64) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3SGateUp, Tile::J8) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3SGateUp, Tile::J16) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3SGateUp, Tile::J24) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3SGateUp, Tile::J32) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3SGateUp, Tile::J40) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3SGateUp, Tile::J48) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq3SGateUp, Tile::J64) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4XsGateUp, Tile::J8) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4XsGateUp, Tile::J16) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4XsGateUp, Tile::J24) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4XsGateUp, Tile::J32) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4XsGateUp, Tile::J40) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4XsGateUp, Tile::J48) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4XsGateUp, Tile::J64) => {
                c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_"
            }
            (Self::Iq4NlGateUp, tile) => Self::Iq4NlDown.fixup_entry(tile),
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
    pub(super) fn adaptive_layout(self, tokens: u32, profile: MmqProfile) -> Result<Layout> {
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
