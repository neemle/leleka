//! The runtime's side of `leleka-memory`: builds the startup plan from what this process is about to allocate, installs
//! the engine's governor (one per engine, held by its `MemoryServices`), locks/guards the sealed KAR memfd, brackets
//! the stack's opening steps with the load ledger, registers the allocation classes in the inventory and hands the
//! report to the status surface.
//!
//! The decisions live in `leleka-memory` (pure, tested on fixtures); this file only gathers the facts and applies the
//! answers.

use crate::settings::{EnvSource, Settings};
use leleka_backend_api::BackendError;
use leleka_memory::ledger::{DeviceSample, OpenStage};
use leleka_memory::{
    CacheWish, Entry, FixedItem, Governor, GovernorConfig, HostFacts, KarForm, MemoryServices, PlanInput, Space,
    VramFacts, When,
};
use leleka_memory_os::{HostProc, real_governor};

mod page_cache;
pub(crate) use page_cache::drop_file_cache;

/// Bytes of a conversation checkpoint (the GDN/PLE images, the draft ring and the index tails): 118 MB measured by the
/// conversation-cache work, used to size `--prompt-cache` against the budget.
pub(crate) const CHECKPOINT_BYTES: u64 = 118 << 20;
/// The routed-expert bank as a RAM copy (`--expert-source resident`):, "page-locked RAM copy (50.3
/// GB)". Replaced by the loader's own report once it has run (`ResidentExpertSourceReport::charged_bytes`).
pub(crate) const RESIDENT_BANK_BYTES: u64 = 50_300_000_000;
/// Pinned staging rings, the MTP pack staging, the CPU pool scratch and the empty-prompt checkpoints taken at open.
/// The same steps with the bank as a RAM copy (`--expert-source resident`): the real service (e2e job 945) took 54,771
/// MiB of `MemAvailable` from the idle holder (68,762 -> 13,991 MiB); minus the 46.85 GiB bank and the 3.09 GiB K/V
/// image that is 3.55 GiB for everything else.
pub(crate) const OTHER_FIXED_ESTIMATE_RESIDENT: u64 = 3686 << 20;
/// Measured on the 5090 (job 911): the opening steps other than the bank and the K/V
/// image took 2,192 MiB of `MemAvailable` (dense weights 946, MTP/executor pins 3,061 minus the 3,168 K/V already
/// counted, native head 487, MoE arena 426, pool 38, ...). 2.5 GiB keeps a margin.
pub(crate) const OTHER_FIXED_ESTIMATE: u64 = 2560 << 20;

/// How the stack was asked to run, as far as memory is concerned (`geometry`: the serving context's cells).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StartArgs {
    pub geometry: leleka_context::geometry::QsaGeometry,
    pub kv_resident: usize,
    pub gpu_budget_bytes: u64,
    /// `None`: no inherited archive (the Original path refuses that elsewhere).
    pub kar_file_backed: Option<bool>,
    /// Bytes the sealed memfd really holds when it is sparse (`None`: the whole pinned archive).
    pub kar_sparse_bytes: Option<u64>,
    pub expert_source_mapped: bool,
    /// `None`: no prefix cache; `Some(None)`: auto; `Some(Some(bytes))`: explicit (0 = off).
    pub prefix: Option<Option<u64>>,
    pub prompt_cache: usize,
}

/// RAM kept for the hot part of a file-mapped expert bank (set by `startup`, read when the prefix budget is resolved at
/// open).
static MAPPED_WORKING_SET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The pages of a file-mapped expert bank are reclaimable, so `MemAvailable` counts them as free, but they are the
/// working set of every decode and prefill: a cache sized into them makes the kernel evict experts and swap anonymous
/// memory instead (laptop, WSL2: VmSwap grew to 4.4 GiB and the swap-out monitor shed repeatedly with a 20 GiB `auto`
/// cache). Half of the host RAM, at most the bank, stays out of the elastic budget.
pub(crate) fn mapped_working_set(mem_total: u64, bank_bytes: u64) -> u64 {
    (mem_total / 2).min(bank_bytes)
}

fn refusal_error(text: String) -> BackendError {
    BackendError { code: leleka_backend_api::ErrorCode::ResourceExhausted, message: text, retryable: false }
}

/// Create (once) and return the governor of `memory`, and start its sampler.
pub(crate) fn install(memory: &MemoryServices, laptop: bool, settings: &Settings) -> Result<Governor, BackendError> {
    if let Some(g) = memory.governor() {
        return Ok(g);
    }
    let facts = HostFacts::probe(&HostProc::default());
    let total = facts.effective_total().unwrap_or(0);
    let cfg = GovernorConfig::from_env(total, laptop, &|k| settings.env().get(k)).map_err(|e| BackendError {
        code: leleka_backend_api::ErrorCode::InvalidRequest,
        message: e,
        retryable: false,
    })?;
    Ok(memory.install(real_governor(cfg)))
}

/// The expert bank's line of the fixed footprint; also publishes the mapped working set the cache budgets subtract.
fn bank_item(g: &Governor, args: &StartArgs, settings: &Settings) -> FixedItem {
    if args.expert_source_mapped {
        let total = g.probe().effective_total().unwrap_or(0);
        // `LELEKA_MAPPED_WORKING_SET_GIB`: the hot part the plan should expect to stay resident when the desktop
        // competes for RAM (the workstation preset on Windows sets it; the OS still decides what is really resident,
        // this is the accounting of the start check and the cache budgets).
        let reserve = settings.serve.mapped_working_set_gib.map_or_else(
            || mapped_working_set(total, RESIDENT_BANK_BYTES),
            |gib| ((gib * (1u64 << 30) as f64) as u64).min(RESIDENT_BANK_BYTES),
        );
        MAPPED_WORKING_SET.store(reserve, std::sync::atomic::Ordering::Release);
        FixedItem::new(
            "expert_bank_working_set",
            reserve,
            Space::HostMapped,
            "min(MemTotal / 2, bank): the hot part of the file-mapped bank, reclaimable but constantly touched",
        )
    } else {
        MAPPED_WORKING_SET.store(0, std::sync::atomic::Ordering::Release);
        FixedItem::new(
            "expert_bank_resident",
            RESIDENT_BANK_BYTES,
            Space::HostPinned,
            "routed experts of shard 0 as a RAM copy (--expert-source resident)",
        )
    }
}

/// The fixed host footprint the plan must fit.
fn fixed_items(g: &Governor, args: &StartArgs, settings: &Settings) -> Vec<FixedItem> {
    let footprint = args.geometry.kv_stream_footprint(args.kv_resident).ok();
    let mut fixed = Vec::new();
    if let Some(f) = footprint {
        fixed.push(FixedItem::new(
            "kv_host_pinned",
            f.pinned_host_bytes as u64,
            Space::HostPinned,
            &format!("12 QSA layers x {} cells x 1056 B (the pinned host image of the whole serving context)", f.cells),
        ));
    }
    fixed.push(bank_item(g, args, settings));
    fixed.push(FixedItem::new(
        "rings_staging_pool_checkpoints",
        if args.expert_source_mapped { OTHER_FIXED_ESTIMATE } else { OTHER_FIXED_ESTIMATE_RESIDENT },
        Space::HostPinned,
        "dense weights host side, native head, MoE arena, MTP pins, CPU pool, empty-prompt checkpoints (measured, \
         spec node memory-safety.md section 3)",
    ));
    fixed
}

fn kar_form(args: &StartArgs) -> KarForm {
    match args.kar_file_backed {
        Some(true) => KarForm::File { bytes: crate::model_binding::kar_ple_source::PINNED_ARCHIVE_BYTES },
        _ => KarForm::MemfdInherited {
            bytes: args.kar_sparse_bytes.unwrap_or(crate::model_binding::kar_ple_source::PINNED_ARCHIVE_BYTES),
        },
    }
}

/// The prefix cache the operator asked for: `None` and an explicit zero are off, an empty budget is automatic.
fn prefix_wish(prefix: Option<Option<u64>>) -> CacheWish {
    match prefix {
        None | Some(Some(0)) => CacheWish::Off,
        Some(None) => CacheWish::Auto,
        Some(Some(bytes)) => CacheWish::Bytes(bytes),
    }
}

/// Plan the host budget before a single model byte is read; refuse with numbers when the fixed footprint does not fit.
pub(crate) fn startup(
    memory: &MemoryServices,
    args: &StartArgs,
    settings: &Settings,
) -> Result<Governor, BackendError> {
    let laptop = args.expert_source_mapped || args.kar_file_backed == Some(true);
    let g = install(memory, laptop, settings)?;
    g.startup(&plan_input(&g, args, settings)).map_err(|r| refusal_error(r.to_string()))?;
    Ok(g)
}

/// What the startup plan is made from: the fixed footprint, the host as it reads now and the operator's cache wishes.
fn plan_input(g: &Governor, args: &StartArgs, settings: &Settings) -> PlanInput {
    let fixed = fixed_items(g, args, settings);
    let resident_complement = settings
        .serve
        .resident_budget_gib
        .filter(|_| args.expert_source_mapped)
        .map(|v| (v * (1u64 << 30) as f64) as u64);
    PlanInput {
        host: g.probe(),
        policy: g.policy(),
        kar: kar_form(args),
        fixed,
        prefix: prefix_wish(args.prefix),
        conversation_checkpoints: if args.prefix.is_some_and(|p| p != Some(0)) { 0 } else { args.prompt_cache as u64 },
        checkpoint_bytes: CHECKPOINT_BYTES,
        resident_complement,
        vram: None,
        vram_budget: args.gpu_budget_bytes,
        vram_fixed_estimate: None,
    }
}

/// Lock the sealed memfd (when the limits allow) and keep the residency guard on it; a no-op for the file-backed
/// archive.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn guard_archive(
    g: &Governor,
    archive: &crate::model_binding::kar_ple_source::InheritedKarArchive,
) -> Result<(), BackendError> {
    use std::os::fd::AsFd;
    if archive.file_backed() {
        return Ok(());
    }
    // A sparse memfd (`--kar-sparse-extents-sha256`) holds only the extents the serve path reads: lock, heal and
    // count those, never a hole (locking a hole allocates zero pages for it).
    let extents = archive.sparse_extents();
    g.guard_archive_extents(
        archive.archive_handle().as_fd(),
        crate::model_binding::kar_ple_source::PINNED_ARCHIVE_BYTES,
        extents.as_deref(),
    )
    .map(|_| ())
    .map_err(|r| refusal_error(r.to_string()))?;
    let (bytes, what) = archive_inventory(extents.as_deref());
    g.inventory().set(
        Entry::new("kar", "memfd", Space::HostShmem, When::Startup, what)
            .bytes(bytes)
            .swappable(g.report()["archive"]["lock"]["outcome"]["outcome"] != "locked"),
    );
    Ok(())
}

/// The inventory line of the sealed memfd: the bytes it holds and what they are.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn archive_inventory(extents: Option<&[(u64, u64)]>) -> (u64, &'static str) {
    match extents {
        Some(spans) => (
            leleka_memory::lock::spans_bytes(spans),
            "the pinned level-2 archive as a SPARSE sealed memfd: only the extents the serve path reads \
             (PLE rows, header, directory); the rest is a hole",
        ),
        None => (
            crate::model_binding::kar_ple_source::PINNED_ARCHIVE_BYTES,
            "the pinned level-2 archive, sealed memfd (55,295,529,472 B), shared with the holder",
        ),
    }
}

/// The device reading for a ledger stage.
pub(crate) fn device_sample(context: &leleka_cuda_driver::Context<'_>) -> Option<DeviceSample> {
    let (free, total) = context.memory_info().ok()?;
    Some(DeviceSample { accounted: context.allocated_bytes() as u64, free: free as u64, total: total as u64 })
}

/// Check the device once it exists: refuse (with numbers) only against a measured footprint, otherwise note.
pub(crate) fn check_vram(
    g: &Governor,
    context: &leleka_cuda_driver::Context<'_>,
    budget: u64,
) -> Result<(), BackendError> {
    match context.memory_info() {
        Ok((free, total)) => g
            .check_vram(VramFacts { free: free as u64, total: total as u64 }, budget, None)
            .map_err(|r| refusal_error(r.to_string())),
        Err(_) => Ok(()),
    }
}

/// A ledger stage around one opening step of the stack (a no-op without a governor).
pub(crate) struct Stage(Option<(Governor, OpenStage)>);

pub(crate) fn begin(memory: &MemoryServices, name: &str, context: Option<&leleka_cuda_driver::Context<'_>>) -> Stage {
    Stage(memory.governor().map(|g| {
        let open = g.ledger().begin(name, g.source(), context.and_then(device_sample));
        (g, open)
    }))
}

pub(crate) fn end(stage: Stage, context: Option<&leleka_cuda_driver::Context<'_>>) {
    if let Some((g, open)) = stage.0 {
        let s = g.ledger().end(open, g.source(), context.and_then(device_sample));
        crate::bringup_trace!(
            "DBG memory stage {}: rss {:+} MiB pinned {:+} MiB avail {:+} MiB dev {:?}",
            s.name,
            s.rss >> 20,
            s.pinned >> 20,
            s.available >> 20,
            s.device_driver.map(|d| d >> 20)
        );
    }
}

/// One inventory class: the component and class names, where its bytes live, when they are paid and the formula.
#[derive(Clone, Copy)]
pub(crate) struct InventoryClass<'a> {
    pub(crate) component: &'a str,
    pub(crate) class: &'a str,
    pub(crate) space: Space,
    pub(crate) when: When,
    pub(crate) formula: &'a str,
}

/// Register or update one inventory class (a no-op without a governor).
pub(crate) fn account(memory: &MemoryServices, class: InventoryClass<'_>, bytes: u64) {
    if let Some(g) = memory.governor() {
        let InventoryClass { component, class, space, when, formula } = class;
        g.inventory().set(Entry::new(component, class, space, when, formula).bytes(bytes));
    }
}

/// Update the bytes of a registered class.
pub(crate) fn set_bytes(memory: &MemoryServices, id: &str, bytes: u64) {
    if let Some(g) = memory.governor() {
        g.inventory().set_bytes(id, bytes);
    }
}

/// After the stack opened: compare the plan with the real post-load availability (logged, and in the report as
/// `plan_check`).
pub(crate) fn post_open(memory: &MemoryServices) {
    if let Some(g) = memory.governor() {
        g.note_post_load(g.available_now());
    }
}

/// The report, freshly rendered (`None` before the governor exists). The status surface serves the sampler's published
/// copy; the smokes want the state at this very moment.
#[allow(dead_code)]
pub(crate) fn report(memory: &MemoryServices) -> Option<String> {
    let g = memory.governor()?;
    g.publish();
    g.published_report()
}

/// The `auto` prefix budget at stack open, or the explicit one clamped to what the host has now.
pub(crate) fn resolve_prefix_budget(
    memory: &MemoryServices,
    budget: crate::qwen_forward::original_serve_stack::PrefixBudget,
    available: Option<u64>,
    complement_pending: u64,
) -> Option<u64> {
    use crate::qwen_forward::original_serve_stack::PrefixBudget as View;
    let g = memory.governor()?;
    let policy = g.policy();
    let complement_pending =
        complement_pending.saturating_add(MAPPED_WORKING_SET.load(std::sync::atomic::Ordering::Acquire));
    let bytes = match budget {
        View::Off => 0,
        View::Auto => leleka_memory::plan::auto_prefix_budget(available, &policy, complement_pending),
        View::Bytes(wish) => {
            let (granted, elastic) =
                leleka_memory::plan::explicit_prefix_budget(wish, available, &policy, complement_pending);
            if granted < wish {
                g.log(&clamp_note(wish, granted, elastic, &policy));
            }
            granted
        }
    };
    g.log(&budget_line(budget, bytes, available, &policy));
    g.set_prefix_budget(bytes);
    Some(bytes)
}

fn clamp_note(wish: u64, granted: u64, elastic: u64, policy: &leleka_memory::Policy) -> String {
    format!(
        "note: prefix cache clamped from {} MiB to {} MiB: only {} MiB are elastic above the {} MiB soft floor",
        wish >> 20,
        granted >> 20,
        elastic >> 20,
        policy.soft_floor >> 20
    )
}

fn budget_line(
    budget: crate::qwen_forward::original_serve_stack::PrefixBudget,
    bytes: u64,
    available: Option<u64>,
    policy: &leleka_memory::Policy,
) -> String {
    use crate::qwen_forward::original_serve_stack::PrefixBudget as View;
    format!(
        "prefix cache budget: {} MiB ({}; {} MiB available at open, {} MiB soft floor, {} MiB reserve)",
        bytes >> 20,
        match budget {
            View::Off => "off".to_owned(),
            View::Auto => "auto: 75 % of what is elastic".to_owned(),
            View::Bytes(wish) => format!("explicit cap {} MiB, never grown by free memory", wish >> 20),
        },
        available.map_or(0, |a| a >> 20),
        policy.soft_floor >> 20,
        policy.reserve >> 20
    )
}

/// Room for the page-locked resident complement: available memory less the soft floor and the reserve.
pub(crate) fn complement_room(memory: &MemoryServices, available: u64) -> u64 {
    match memory.governor() {
        Some(g) => {
            let p = g.policy();
            available.saturating_sub(p.soft_floor + p.reserve)
        }
        None => available.saturating_sub(4 << 30).saturating_sub(256 << 20),
    }
}

/// Windows has no sealed memfd: the archive is always file-backed (`InheritedKarArchive::open_read_only_file`), so
/// there is nothing to lock or guard.
#[cfg(target_os = "windows")]
pub(crate) fn guard_archive(
    _g: &Governor,
    _archive: &crate::model_binding::kar_ple_source::InheritedKarArchive,
) -> Result<(), BackendError> {
    Ok(())
}
