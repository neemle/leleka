//! The small identity and constants types of the input binding: `Display` text of `InputBindingError`, the identity
//! that ties a weights handle to its binding, the index and kind of a bound layer, and the `InputConstants` read from
//! the artifact (PLE head offsets and vocabularies, EOS, context length) with their validation.

use super::{
    BindingIdentity, BindingSeal, BoundLayer, BoundLayerKind, InputBindingError, InputConstants, InputResult,
    Qwen4ExpArtifact, Rc, fmt,
};
use crate::qwen_forward::contract::Dimension;
use leleka_cuda_driver::ServingContext;

impl fmt::Display for InputBindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Qwen input binding rejected: {self:?}")
    }
}
impl std::error::Error for InputBindingError {}
impl BindingIdentity {
    pub(super) fn new(serving_cells: u64, dims: leleka_cuda_driver::Dims) -> Self {
        Self(Rc::new(BindingSeal { serving_cells, dims }))
    }
    /// The widths and counts of the kernel set the model was bound under.
    pub(crate) fn dims(&self) -> leleka_cuda_driver::Dims {
        self.0.dims
    }
    pub(crate) fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
    /// The trunk layers of the model: the bound of every `LayerId` built for this binding.
    pub(crate) fn layers(&self) -> u32 {
        self.0.dims.layers as u32
    }
    /// The `LayerId` dimension of the model (its trunk layers).
    pub(crate) fn layer_dimension(&self) -> Dimension {
        Dimension::new(self.0.dims.layers as u64).expect("the layers of a kernel set are a positive i32")
    }
    /// The serving context in cells (the bound of every `Position`) the model was bound under.
    pub(crate) fn bound_cells(&self) -> u64 {
        self.0.serving_cells
    }
    /// The `Position` dimension of the serving context the model was bound under: every `Position` built for this
    /// binding shares it.
    pub(crate) fn position_dimension(&self) -> Dimension {
        // The cell count was validated when the binding was made (positive, at most the charter ceiling).
        Dimension::new(self.0.serving_cells).expect("serving cells are a validated positive i32")
    }
}
impl BoundLayer {
    pub(crate) fn index(&self) -> u32 {
        self.index
    }
    pub(crate) fn kind(&self) -> BoundLayerKind {
        self.kind
    }
}
impl InputConstants {
    pub(super) fn from_artifact(
        artifact: &Qwen4ExpArtifact,
        serving: &ServingContext,
        ple_rows: u64,
    ) -> InputResult<Self> {
        let t = artifact.topology();
        let geometry = &serving.kernel_set.geometry;
        if t.embedding_length() != geometry.embedding_length
            || t.hc_count() != geometry.hc_count
            || t.ple_layers() != [1]
            || t.context_length() != geometry.context_length
        {
            return Err(InputBindingError::Metadata);
        }
        let constants = Self {
            offsets: t.ple_head_offsets().try_into().map_err(|_| InputBindingError::Metadata)?,
            vocabularies: t.ple_head_vocab_sizes().try_into().map_err(|_| InputBindingError::Metadata)?,
            multipliers: t.ple_layer_multipliers().try_into().map_err(|_| InputBindingError::Metadata)?,
            eos: t.ple_eos_token_id(),
            context_length: t.context_length(),
            serving_cells: u32::try_from(serving.geometry.cells()).map_err(|_| InputBindingError::Metadata)?,
            ple_rows,
        };
        constants.validate()?;
        Ok(constants)
    }
    pub(super) fn validate(&self) -> InputResult<()> {
        if self.eos != 248_044 {
            return Err(InputBindingError::Metadata);
        }
        for (&offset, &vocabulary) in self.offsets.iter().zip(&self.vocabularies) {
            if vocabulary == 0 || offset.checked_add(vocabulary).is_none_or(|end| end > self.ple_rows) {
                return Err(InputBindingError::Metadata);
            }
        }
        Ok(())
    }
    /// Rows of the n-gram table.
    pub(crate) fn ple_rows(&self) -> u64 {
        self.ple_rows
    }
    pub(crate) fn offsets(&self) -> &[u64; 16] {
        &self.offsets
    }
    pub(crate) fn vocabularies(&self) -> &[u64; 16] {
        &self.vocabularies
    }
    pub(crate) fn multipliers(&self) -> &[u64; 3] {
        &self.multipliers
    }
    pub(crate) fn eos(&self) -> u32 {
        self.eos
    }
    /// The serving context in cells (the bound of every `Position`): 262144 unless the backend served a
    /// larger one. NOT the artifact's metadata value; that is [`Self::trained_context`].
    pub(crate) fn serving_context_cells(&self) -> u32 {
        self.serving_cells
    }
    /// The same bound as `u64`, the width of a sequence position.
    pub(crate) fn bound_cells(&self) -> u64 {
        u64::from(self.serving_cells)
    }
    /// The context the artifact was trained over (`context_length` metadata), validated against the kernel set.
    #[allow(dead_code)]
    pub(crate) fn trained_context(&self) -> u32 {
        self.context_length
    }
}
