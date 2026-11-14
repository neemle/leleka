//! Factories of the Native and the evaluation-only backends: the Rust-native preview decoder chain (`preview-path`).
use super::{
    Backend, BackendError, EvaluationExecution, EvaluationObserver, NativeBackendConfig, OwnerExecution, invalid,
    spawn_backend_configured,
};

pub fn spawn_backend(config: NativeBackendConfig) -> Result<Box<dyn Backend>, BackendError> {
    spawn_backend_inner(config, None, EvaluationExecution::Native)
}
/// Explicit operator-selected experiment. Selection is fixed for this owner
/// lifetime and does not certify quality, speed or long-context completion.
/// The existing typed KAR PLE MTP Load remains mandatory; no observer is needed.
pub fn spawn_backend_experimental_native_integer_iq3_windowed256_retained_gr(
    config: NativeBackendConfig,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none()) || config.mtp_source.is_none() {
        return Err(invalid("IQ3 windowed256 retained GR experiment requires KAR PLE and MTP sources"));
    }
    spawn_backend_inner(config, None, EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr)
}
/// Explicit public evaluation only. Normal serving has no observer and never
/// exposes token IDs; this does not change the RPC or backend protocol.
pub fn spawn_backend_observed(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    spawn_backend_inner(config, Some(observer), EvaluationExecution::Native)
}
/// Private evaluation candidate only: fixed operator selection for subsequent
/// typed model Load. Neither RPCs nor normal spawns can choose this policy.
/// Still experimental; selection is not a quality/performance certificate.
pub fn spawn_backend_observed_resident_mmq(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none()) || config.mtp_source.is_none() {
        return Err(invalid("resident MMQ evaluation requires KAR PLE and MTP sources"));
    }
    spawn_backend_inner(config, Some(observer), EvaluationExecution::ExperimentalResidentMmq)
}
/// Explicit evaluation-only native-certified activation policy. This retains
/// original MMQ tensor kernels and does not certify model quality or speed.
pub fn spawn_backend_observed_native_resident_mmq(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none()) || config.mtp_source.is_none() {
        return Err(invalid("native-certified resident MMQ evaluation requires KAR PLE and MTP sources"));
    }
    spawn_backend_inner(config, Some(observer), EvaluationExecution::ExperimentalNativeResidentMmq)
}
/// Explicit operator evaluation candidate only: IQ3 GU integer MMA with native
/// integer truncation/order. Ineligible GU layers use actual native execution.
/// Down retains existing candidate arithmetic; no quality/performance admission.
/// Normal spawns, RPCs, configuration and production defaults cannot select it.
pub fn spawn_backend_observed_native_integer_iq3_mmq(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none()) || config.mtp_source.is_none() {
        return Err(invalid("IQ3 integer MMA evaluation requires KAR PLE and MTP sources"));
    }
    spawn_backend_inner(config, Some(observer), EvaluationExecution::ExperimentalNativeIntegerIq3Mmq)
}
/// Explicit private evaluation: real outer256 with bounded64 kernels and
/// retained GR transport. Native MoE arithmetic and normal serving are kept.
/// This selection is experimental, not a quality or performance certificate.
pub fn spawn_backend_observed_windowed256_retained_gr(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none()) || config.mtp_source.is_none() {
        return Err(invalid("windowed256 retained GR evaluation requires KAR PLE and MTP sources"));
    }
    spawn_backend_inner(config, Some(observer), EvaluationExecution::ExperimentalWindowed256RetainedGr)
}
/// Explicit private evaluation composition: outer256 retained GR transport,
/// IQ3-only native-order integer GU, and native whole-layer fallback for other GU.
/// Down keeps existing candidate arithmetic. No quality/performance admission;
/// normal spawns, RPCs and production configuration cannot select this policy.
pub fn spawn_backend_observed_native_integer_iq3_windowed256_retained_gr(
    config: NativeBackendConfig,
    observer: EvaluationObserver,
) -> Result<Box<dyn Backend>, BackendError> {
    if (config.kar_ple_source.is_none() && config.kar_ple_inherited.is_none()) || config.mtp_source.is_none() {
        return Err(invalid("IQ3 windowed256 retained GR evaluation requires KAR PLE and MTP sources"));
    }
    spawn_backend_inner(config, Some(observer), EvaluationExecution::ExperimentalNativeIntegerIq3Windowed256RetainedGr)
}
pub(super) fn spawn_backend_inner(
    config: NativeBackendConfig,
    observer: Option<EvaluationObserver>,
    execution: EvaluationExecution,
) -> Result<Box<dyn Backend>, BackendError> {
    spawn_backend_configured(config, observer, OwnerExecution { original: None, kind: execution, optimized: None })
}
