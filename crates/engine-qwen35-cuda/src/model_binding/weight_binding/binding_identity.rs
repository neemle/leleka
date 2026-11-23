//! The small identity and constants types of the input binding: `Display` text of `InputBindingError`, the identity
//! that ties a weights handle to its binding, the index and kind of a bound layer, and the `InputConstants` read from
//! the artifact (PLE head offsets and vocabularies, EOS, context length) with their validation.

use super::{
    BindingIdentity, BindingSeal, BoundLayer, BoundLayerKind, InputBindingError, InputConstants, InputResult, PLE_ROWS,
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
    pub(super) fn new(serving_cells: u64) -> Self {
        Self(Rc::new(BindingSeal { serving_cells }))
    }
    pub(crate) fn matches(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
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
    pub(super) fn from_artifact(artifact: &Qwen4ExpArtifact, serving: &ServingContext) -> InputResult<Self> {
        let t = artifact.topology();
        if t.embedding_length() != 2560 || t.hc_count() != 4 || t.ple_layers() != [1] {
            return Err(InputBindingError::Metadata);
        }
        let constants = Self {
            offsets: t.ple_head_offsets().try_into().map_err(|_| InputBindingError::Metadata)?,
            vocabularies: t.ple_head_vocab_sizes().try_into().map_err(|_| InputBindingError::Metadata)?,
            multipliers: t.ple_layer_multipliers().try_into().map_err(|_| InputBindingError::Metadata)?,
            eos: t.ple_eos_token_id(),
            context_length: t.context_length(),
            serving_cells: u32::try_from(serving.geometry.cells()).map_err(|_| InputBindingError::Metadata)?,
        };
        constants.validate()?;
        Ok(constants)
    }
    pub(super) fn validate(&self) -> InputResult<()> {
        if self.eos != 248_044 || self.context_length != 262_144 {
            return Err(InputBindingError::Metadata);
        }
        for (&offset, &vocabulary) in self.offsets.iter().zip(&self.vocabularies) {
            if vocabulary == 0 || offset.checked_add(vocabulary).is_none_or(|end| end > PLE_ROWS) {
                return Err(InputBindingError::Metadata);
            }
        }
        Ok(())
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
    /// The serving context in cells (the bound of every `Position`): 262144 unless the process configured a
    /// larger one. NOT the artifact's metadata value; that is [`Self::trained_context`].
    pub(crate) fn context_length(&self) -> u32 {
        self.serving_cells
    }
    /// The same bound as `u64`, the width of a sequence position.
    pub(crate) fn bound_cells(&self) -> u64 {
        u64::from(self.serving_cells)
    }
    /// The context the artifact was trained over (`context_length` metadata), validated to be 262144.
    #[allow(dead_code)]
    pub(crate) fn trained_context(&self) -> u32 {
        self.context_length
    }
}
