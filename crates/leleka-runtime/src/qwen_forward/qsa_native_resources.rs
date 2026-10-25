//! Eager model-lifetime mode17 resources, before the routed cache budget grows.
//! Host canonical/mapped ownership is separate from the request transient cap.
use super::{
    contract::{Error, Result},
    qsa_index::driver_error,
};
use leleka_cuda_driver::{
    Context, QsaNativeDecode, QsaNativeGate, QsaPromptAttention, QsaPromptIndexWorkspace,
    QsaPromptKv, QsaPromptStage,
};
#[cfg_attr(target_os = "windows", allow(unused_imports))]
use std::{cell::Cell, fs::File, io::Read, rc::Rc};
const LAYERS: usize = 12;
/// Byte sizes of one layer's canonical host image for the serving context (262144 cells unless configured),
/// derived from `leleka_context::geometry`; identical to the previous literals at the default.
struct Sizes {
    payload: usize,
    metadata: usize,
    index_image: usize,
}
fn sizes() -> Result<Sizes> {
    let cells = super::contract::serving_cells() as usize;
    let g = leleka_context::geometry::QsaGeometry::new(cells).map_err(|_| Error::InvalidDimension)?;
    Ok(Sizes {
        payload: g.host_payload_bytes().map_err(|_| Error::Overflow)?,
        // Actual bounded backing-directory/header metadata and index key/tail images. Prefixes share real
        // immutable completed backing; these bytes are charged once as persistent model/session capacity,
        // never as the transient 512 MiB cap.
        metadata: g.canonical_metadata_bytes().map_err(|_| Error::Overflow)?,
        index_image: g.index_image_bytes().map_err(|_| Error::Overflow)?,
    })
}
const FUTURE_HEADROOM: u64 = 8 * 1024 * 1024 * 1024;
pub(super) struct NativeQsaResources<'ctx> {
    context: &'ctx Context<'ctx>,
    failed: Rc<Cell<bool>>,
    pub(super) index: Option<QsaPromptIndexWorkspace<'ctx>>,
    pub(super) stage: Option<QsaPromptStage<'ctx>>,
    pub(super) attention: Option<QsaPromptAttention<'ctx>>,
    pub(super) decode: Option<QsaNativeDecode<'ctx>>,
    pub(super) gate: Option<QsaNativeGate<'ctx>>,
    pub(super) kv: Vec<QsaPromptKv<'ctx>>,
    host_pinned_bytes: usize,
    host_canonical_limit: usize,
}
impl<'ctx> NativeQsaResources<'ctx> {
    pub(super) fn new(context: &'ctx Context<'ctx>, failed: Rc<Cell<bool>>) -> Result<Self> {
        Self::new_for_prompt(context,failed,64)
    }
    pub(super) fn new_for_prompt(context:&'ctx Context<'ctx>,failed:Rc<Cell<bool>>,capacity:usize)->Result<Self> {
        if !(1..=8192).contains(&capacity) {return Err(Error::InvalidDimension);}
        let sizes = sizes()?;
        let host_canonical_limit = LAYERS * (sizes.payload + sizes.metadata + sizes.index_image);
        // Every real mapped bank has four16-aligned runs plus1024B allocation
        // slack from the literal Original pool layout. Canonical rollback bytes
        // remain independently charged: mapped storage is mutable, not a snapshot.
        let mapped = LAYERS * (sizes.payload + 1024);
        admit_host(
            mapped
                .checked_add(host_canonical_limit)
                .ok_or(Error::Overflow)?,
        )?;
        let mut owner = Self {
            context,
            failed,
            index: None,
            stage: None,
            attention: None,
            decode: None,
            gate: None,
            kv: Vec::new(),
            host_pinned_bytes: 0,
            host_canonical_limit,
        };
        owner
            .kv
            .try_reserve_exact(LAYERS)
            .map_err(|_| Error::InputAllocation)?;
        let operation = (|| {
            owner.index = Some(if capacity==64 {context.qsa_prompt_index_workspace()}else{context.qsa_prompt_index_workspace_for_capacity(capacity)}.map_err(driver_error)?);
            owner.stage = Some(context.qsa_prompt_stage().map_err(driver_error)?);
            owner.attention = Some(if capacity==64 {context.qsa_prompt_attention()}else{context.qsa_prompt_attention_for_capacity(capacity)}.map_err(driver_error)?);
            owner.decode = Some(context.qsa_native_decode().map_err(driver_error)?);
            owner.gate = Some(context.qsa_native_gate().map_err(driver_error)?);
            for _ in 0..LAYERS {
                let kv = context.qsa_prompt_kv().map_err(driver_error)?;
                let bytes = kv.pinned_host_bytes();
                if bytes != sizes.payload + 1024 {
                    let _ = kv.close();
                    return Err(Error::InvalidDimension);
                }
                owner.host_pinned_bytes = owner
                    .host_pinned_bytes
                    .checked_add(bytes)
                    .ok_or(Error::Overflow)?;
                owner.kv.push(kv);
            }
            if owner.host_pinned_bytes != mapped {
                return Err(Error::InvalidDimension);
            }
            Ok(())
        })();
        if let Err(primary) = operation {
            let _ = owner.close();
            return Err(primary);
        }
        Ok(owner)
    }
    pub(super) fn validate(&self, context: &Context<'_>) -> Result<()> {
        if !std::ptr::eq(context, self.context) {
            return Err(Error::IdentityMismatch);
        }
        if self.failed.get()
            || self.kv.len() != LAYERS
            || self.kv.iter().any(QsaPromptKv::is_failed)
            || self
                .index
                .as_ref()
                .is_none_or(QsaPromptIndexWorkspace::is_failed)
            || self.stage.as_ref().is_none_or(QsaPromptStage::is_failed)
            || self
                .attention
                .as_ref()
                .is_none_or(QsaPromptAttention::is_failed)
            || self.decode.as_ref().is_none_or(QsaNativeDecode::is_failed)
            || self.gate.as_ref().is_none_or(QsaNativeGate::is_failed)
        {
            return Err(Error::CudaExecution);
        }
        Ok(())
    }
    pub(super) fn layer_slot(layer: u32) -> Result<usize> {
        if layer >= 48 || layer % 4 != 3 {
            return Err(Error::InvalidLayer);
        }
        Ok(layer as usize / 4)
    }
    pub(super) fn canonical_limit(&self) -> usize {
        self.host_canonical_limit
    }
    pub(super) fn pinned_bytes(&self) -> usize {
        self.host_pinned_bytes
    }
    pub(super) fn close(mut self) -> Result<()> {
        let mut result = self.failed.get().then_some(Error::CudaExecution);
        for kv in self.kv.drain(..) {
            if let Err(e) = kv.close().map_err(driver_error) {
                if result.is_none() {
                    result = Some(e);
                }
                self.failed.set(true);
            }
        }
        if let Some(x) = self.gate.take() {
            if let Err(e) = x.close().map_err(driver_error) {
                if result.is_none() {
                    result = Some(e);
                }
                self.failed.set(true);
            }
        }
        if let Some(x) = self.decode.take() {
            if let Err(e) = x.close().map_err(driver_error) {
                if result.is_none() {
                    result = Some(e);
                }
                self.failed.set(true);
            }
        }
        if let Some(x) = self.attention.take() {
            if let Err(e) = x.close().map_err(driver_error) {
                if result.is_none() {
                    result = Some(e);
                }
                self.failed.set(true);
            }
        }
        if let Some(x) = self.stage.take() {
            if let Err(e) = x.close().map_err(driver_error) {
                if result.is_none() {
                    result = Some(e);
                }
                self.failed.set(true);
            }
        }
        if let Some(x) = self.index.take() {
            if let Err(e) = x.close().map_err(driver_error) {
                if result.is_none() {
                    result = Some(e);
                }
                self.failed.set(true);
            }
        }
        result.map_or(Ok(()), Err)
    }
}
// This physical snapshot is not a reservation against another process. The
// closed actor owns the typed capacity and actual allocations; every later
// native request retains its own separate transient admission.
fn admit_host(bytes: usize) -> Result<()> {
    let needed = u64::try_from(bytes)
        .map_err(|_| Error::Overflow)?
        .checked_add(FUTURE_HEADROOM)
        .ok_or(Error::Overflow)?;
    let mut text = String::new();
    #[cfg(not(target_os = "windows"))]
    File::open("/proc/meminfo")
        .map_err(|_| Error::InputAllocation)?
        .take(65537)
        .read_to_string(&mut text)
        .map_err(|_| Error::InputAllocation)?;
    // Windows: the same text, rendered from GlobalMemoryStatusEx by leleka-memory.
    #[cfg(target_os = "windows")]
    {
        use leleka_memory::ProcSource;
        text = leleka_memory::RealProc.read("/proc/meminfo").map_err(|_| Error::InputAllocation)?;
    }
    if text.len() > 65536 {
        return Err(Error::InputAllocation);
    }
    let (mut total, mut available) = (None, None);
    for line in text.lines() {
        let mut parts = line.split_ascii_whitespace();
        let Some(key) = parts.next() else { continue };
        let out = match key {
            "MemTotal:" => &mut total,
            "MemAvailable:" => &mut available,
            _ => continue,
        };
        if out.is_some() {
            return Err(Error::InputAllocation);
        }
        let value = parts
            .next()
            .ok_or(Error::InputAllocation)?
            .parse::<u64>()
            .map_err(|_| Error::InputAllocation)?;
        if parts.next() != Some("kB") || parts.next().is_some() {
            return Err(Error::InputAllocation);
        }
        *out = Some(value.checked_mul(1024).ok_or(Error::Overflow)?);
    }
    let total = total.ok_or(Error::InputAllocation)?;
    let available = available.ok_or(Error::InputAllocation)?;
    if total == 0 || available > total || available < needed {
        return Err(Error::InputAllocation);
    }
    Ok(())
}
