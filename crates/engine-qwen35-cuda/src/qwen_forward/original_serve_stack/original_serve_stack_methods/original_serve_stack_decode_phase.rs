//! Moved out of the parent module by STRA-338: impl OriginalServeStack (4).

#[allow(unused_imports)]
use super::*;

#[path = "original_serve_stack_decode_phase/decode_steps.rs"]
mod decode_steps;
#[path = "original_serve_stack_decode_phase/decode_view.rs"]
mod decode_view;

impl<'a, 'ctx> OriginalServeStack<'a, 'ctx> {
    /// Hand the twelve QSA owners to a fresh verifier and run the request's decode phase over it.
    pub(in super::super) fn decode_phase(
        &mut self,
        request: &ServeRequest,
        emit: &mut dyn FnMut(&[i32]) -> Result<()>,
        cancel: &mut dyn FnMut() -> bool,
    ) -> std::result::Result<ServeOutcome, SpecError> {
        let (sampling, staged) = self.decode_stage(request)?;
        let mut view = self.decode_view(&staged.shared);
        let assembled = view.assemble(&staged)?;
        let resources = view.resolve(assembled)?;
        view.serve(request, sampling, resources, (emit, cancel))
    }
}
