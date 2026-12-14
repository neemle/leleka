//! Tile widths (J8..J64) and MmqFormat tables of the MMQ path: the original mul_mat_q and stream-k fixup kernel
//! entry symbols per format and tile, format geometry, and the (adaptive) Layout of a projection for a token count.

use super::{CStr, Error, Layout, MmqFormat, MmqProfile, Result, Tile};
use leleka_model_format::qwen4exp::{ServedExpertForm, TRELLIS_BLOCK_BYTES};

/// Original `mul_mat_q` entry symbols by `MmqFormat::index()` row and `Tile::index()` column.
const MMQ_ENTRIES: [[&CStr; 7]; 6] = [
    [
        c"_Z9mul_mat_qIL9ggml_type18ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type18ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type18ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type18ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type18ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type18ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type18ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
    ],
    [
        c"_Z9mul_mat_qIL9ggml_type22ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type22ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type22ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type22ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type22ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type22ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type22ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
    ],
    [
        c"_Z9mul_mat_qIL9ggml_type20ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type20ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type20ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type20ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type20ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type20ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type20ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
    ],
    [
        c"_Z9mul_mat_qIL9ggml_type42ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type42ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type42ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type42ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type42ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type42ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type42ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
    ],
    [
        c"_Z9mul_mat_qIL9ggml_type21ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type21ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type21ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type21ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type21ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type21ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type21ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
    ],
    [
        c"_Z9mul_mat_qIL9ggml_type23ELi8ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type23ELi16ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type23ELi24ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type23ELi32ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type23ELi40ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type23ELi48ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
        c"_Z9mul_mat_qIL9ggml_type23ELi64ELb0EEvPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_",
    ],
];

/// Original stream-k fixup entry symbols, same indexing as `MMQ_ENTRIES`.
const MMQ_FIXUP_ENTRIES: [[&CStr; 7]; 6] = [
    [
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type18ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    ],
    [
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type22ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    ],
    [
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type20ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    ],
    [
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type42ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    ],
    [
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type21ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    ],
    [
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi8ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi16ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi24ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi32ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi40ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi48ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
        c"_Z24mul_mat_q_stream_k_fixupIL9ggml_type23ELi64ELb0EEvPKiS2_PfS3_5uint3iiiS4_iS4_iS4_",
    ],
];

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
    /// The row of the entry tables of this format; the formats only the grouped prompt module serves have none.
    pub(crate) fn index(self) -> Result<usize> {
        match self {
            Self::Iq3XxsGateUp => Ok(0),
            Self::Iq2SGateUp => Ok(1),
            Self::Iq4NlDown | Self::Iq4NlGateUp => Ok(2),
            Self::Q2Down => Ok(3),
            Self::Iq3SGateUp => Ok(4),
            Self::Iq4XsGateUp => Ok(5),
            _ => Err(Error::UnsupportedProjection),
        }
    }
    pub(crate) fn entry(self, tile: Tile) -> Result<&'static CStr> {
        Ok(MMQ_ENTRIES[self.index()?][tile.index()])
    }
    pub(crate) fn fixup_entry(self, tile: Tile) -> Result<&'static CStr> {
        Ok(MMQ_FIXUP_ENTRIES[self.index()?][tile.index()])
    }
    /// Whether the format is the Down projection of an expert (its matrix is hidden x ff, not ff x hidden).
    pub(crate) fn is_down(self) -> bool {
        matches!(
            self,
            Self::Iq4NlDown
                | Self::Q2Down
                | Self::Iq3XxsDown
                | Self::Iq3SDown
                | Self::Iq2SDown
                | Self::Q8Down
                | Self::TrellisDown
        )
    }
    /// The form of weight-file experts this format multiplies; `None` for a format of the GGUF files.
    pub(crate) fn weight_file_form(self) -> Option<ServedExpertForm> {
        match self {
            Self::Q8GateUp | Self::Q8Down => Some(ServedExpertForm::Q8),
            Self::TrellisGateUp | Self::TrellisDown => Some(ServedExpertForm::Trellis),
            _ => None,
        }
    }
    /// The formats whose kernels and layout exist only for the Qwen4-35B kernel set.
    pub(crate) fn qwen4_only(self) -> bool {
        matches!(
            self,
            Self::Iq2XxsGateUp
                | Self::Iq2XsGateUp
                | Self::Iq3XxsDown
                | Self::Iq3SDown
                | Self::Iq2SDown
                | Self::Iq1MGateUp
                | Self::Q8GateUp
                | Self::Q8Down
                | Self::TrellisGateUp
                | Self::TrellisDown
        )
    }
    /// Words of shared memory per row of the weight tile: the Q3_K layout of the IQ2_XS / IQ2_S kernels, else Q8_0.
    pub(crate) fn tile_stride(self) -> u32 {
        if matches!(self, Self::Iq2SGateUp | Self::Iq2XsGateUp | Self::Iq2SDown) { 84 } else { 76 }
    }
    /// (qk, block bytes, shared bytes) of the format; the rows and columns follow the active profile.
    fn block(self) -> (u32, usize, u32) {
        match self {
            Self::Iq3XxsGateUp | Self::Iq3XxsDown => (256, 98, 48384),
            Self::Iq2SGateUp | Self::Iq2SDown => (256, 82, 52480),
            Self::Iq4NlDown | Self::Iq4NlGateUp => (32, 18, 48384),
            Self::Q2Down => (64, 18, 48384),
            Self::Iq3SGateUp | Self::Iq3SDown => (256, 110, 48384),
            Self::Iq4XsGateUp => (256, 136, 48384),
            Self::Iq2XxsGateUp => (256, 66, 48384),
            Self::Iq1MGateUp => (256, 56, 48384),
            Self::Iq2XsGateUp => (256, 74, 52480),
            Self::Q8GateUp | Self::Q8Down | Self::TrellisGateUp | Self::TrellisDown => self.weight_file_block(),
        }
    }
    /// `block` of a format of expert weight files. The trellis formats use the IQ3_S tile (their kernels are its
    /// templates with the tile load replaced).
    fn weight_file_block(self) -> (u32, usize, u32) {
        if matches!(self, Self::Q8GateUp | Self::Q8Down) { (32, 34, 48384) } else { (256, TRELLIS_BLOCK_BYTES, 48384) }
    }
    /// (rows, columns, qk, block bytes, shared bytes) of the format's matrix, in the geometry of the active kernel set.
    fn geometry(self) -> (u32, u32, u32, usize, u32) {
        let dims = crate::arch_ptx::active_kernel_set().geometry.dims();
        let (ff, hidden) = (dims.ff as u32, dims.n as u32);
        let (rows, columns) = if self.is_down() { (hidden, ff) } else { (ff, hidden) };
        let (qk, block_bytes, shared) = self.block();
        (rows, columns, qk, block_bytes, shared)
    }
    pub(crate) fn layout(self, tokens: u32) -> Result<Layout> {
        if !(1..=64).contains(&tokens) {
            return Err(Error::InvalidProjectionShape);
        }
        let (rows, columns, qk, block_bytes, shared) = self.geometry();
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
        let stride = self.tile_stride();
        l.shared = 128 * stride * 4 + j * 4 + (j * 144).div_ceil(1024) * 1024;
        Ok(l)
    }
}
