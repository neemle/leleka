//! `LELEKA_DRAFT_CHECK_MERGE` (off by default): the adjacent finite and Q8_1 scale guards of a draft step program are
//! launched as one `mtp_original_check_batch` (docs/experiments/step-ledger.md, row O8). The grouping and the
//! descriptor are the pure `leleka_cuda_model::draft_check_batch`; this module classifies the commands of the two
//! command lists (the scalar prefix and the tail), builds the batched commands, owns the batch module and launches it.
//!
//! Only checks that are neighbours in the list are grouped, so no check moves across another command.

use super::{
    Arg, Arguments, Context, Error, F, FA, FM, FullCommand, LaunchShape, Module, Rc, Result, ScalarCommand, combine,
    symbols,
};
#[cfg(test)]
use super::TAIL_ENTRIES;
use leleka_cuda_model::draft_check_batch::{self as batch, Check, CheckKind, THREADS};

/// Placeholder asset of a batched check in both command lists (the real module tables are far shorter).
const BATCH_ASSET: usize = usize::MAX;
/// Module of the single-check kernels in the tail command list, and their entries (finite, Q8_1 scales).
const TAIL_CHECKS: usize = 18;
const TAIL_CHECK_ENTRIES: (usize, usize) = (0, 1);
/// The same in the scalar prefix command list.
const PREFIX_CHECKS: usize = 2;
const PREFIX_CHECK_ENTRIES: (usize, usize) = (11, 12);
/// The first prefix commands are the status reset and the embedding lookup; the native embedding is captured by their
/// index, so they stay where they are.
const PREFIX_KEEP: usize = 2;

/// The sealed batch module, loaded once for each of the two launch interfaces of the program.
pub(super) struct CheckBatchModules {
    tail: Rc<FM>,
    prefix: Rc<Module>,
}

impl CheckBatchModules {
    /// Loads the sealed `mtp_original_check_batch.ptx` into `context`.
    pub(super) fn load(context: &Context<'_>) -> Result<Self> {
        let g = context.enter().inspect_err(|_| {
            context.poison();
            context.retain_driver();
        })?;
        let loaded = Self::load_current();
        let pop = g.finish();
        if pop.is_err() {
            context.poison();
            context.retain_driver();
        }
        combine(loaded, pop)
    }

    fn load_current() -> Result<Self> {
        let (ptx, entries) = (symbols::CHECK_BATCH.0, symbols::CHECK_BATCH.1);
        let sealed = crate::sealed_ptx::pinned(ptx, Some(symbols::CHECK_BATCH_PIN));
        let ptx = sealed.ok_or(Error::UnsupportedQwenOperation)?;
        Ok(Self { tail: Rc::new(FM::load(ptx, entries)?), prefix: Rc::new(Module::load(ptx, entries)?) })
    }
}

/// Is `shape` the launch shape of the separate check of `check`?
fn is_single_launch(shape: &LaunchShape, check: &Check) -> bool {
    shape.dims.grid == [check.single_grid(), 1, 1] && shape.dims.block == [THREADS, 1, 1] && shape.shared == 0
}

fn check_of(kind: CheckKind, words: (u64, i32, u64), shape: &LaunchShape) -> Option<Check> {
    let (data, count, flag) = words;
    let check = Check { kind, data, count: u32::try_from(count).ok()?, flag };
    is_single_launch(shape, &check).then_some(check)
}

/// Which single-check kernel `(asset, index)` is, given the module and the entries of the list.
fn kind_of((asset, index): (usize, usize), module: usize, entries: (usize, usize)) -> Option<CheckKind> {
    if asset != module {
        None
    } else if index == entries.0 {
        Some(CheckKind::Finite)
    } else if index == entries.1 {
        Some(CheckKind::Q8Scale)
    } else {
        None
    }
}

/// The check a tail command is, if it is exactly one separate check launch.
fn tail_check(command: &FullCommand) -> Option<Check> {
    let kind = kind_of((command.asset, command.index), TAIL_CHECKS, TAIL_CHECK_ENTRIES)?;
    check_of(kind, command.args.check_words()?, &command.shape)
}

/// The check a scalar prefix command is, if it is exactly one separate check launch.
fn prefix_check(command: &ScalarCommand) -> Option<Check> {
    let ScalarCommand::Kernel { asset, index, shape, args } = command else { return None };
    let kind = kind_of((*asset, *index), PREFIX_CHECKS, PREFIX_CHECK_ENTRIES)?;
    check_of(kind, args.check_words()?, shape)
}

fn batch_shape(launch: &batch::BatchLaunch) -> LaunchShape {
    LaunchShape::new(launch.grid, [THREADS, 1, 1], 0)
}

fn tail_batch(checks: &[Check]) -> Result<FullCommand> {
    let launch = batch::encode(checks)?;
    let shape = batch_shape(&launch);
    Ok(FullCommand { asset: BATCH_ASSET, index: 0, shape, args: FA::new(vec![F::GrMulti(launch.words)])? })
}

fn prefix_batch(checks: &[Check]) -> Result<ScalarCommand> {
    let launch = batch::encode(checks)?;
    let shape = batch_shape(&launch);
    Ok(ScalarCommand::Kernel {
        asset: BATCH_ASSET,
        index: 0,
        shape,
        args: Arguments::new(vec![Arg::GrMulti(launch.words)])?,
    })
}

/// The tail commands with every run of adjacent checks launched as one batch.
pub(super) fn merge_tail(commands: Vec<FullCommand>) -> Result<Vec<FullCommand>> {
    batch::merge_adjacent(commands, 0, tail_check, tail_batch)
}

/// The scalar prefix commands with every run of adjacent checks launched as one batch.
pub(super) fn merge_prefix(commands: Vec<ScalarCommand>) -> Result<Vec<ScalarCommand>> {
    batch::merge_adjacent(commands, PREFIX_KEEP, prefix_check, prefix_batch)
}

/// Launch one command of a scalar prefix list (the catch-up and the step prefix).
pub(super) fn launch_prefix_command(
    modules: &[Rc<Module>; 6],
    batch: Option<&CheckBatchModules>,
    stream: usize,
    command: &mut ScalarCommand,
) -> Result<()> {
    let ScalarCommand::Kernel { asset, index, shape, args } = command else {
        return Err(Error::InvalidQwenShape);
    };
    if *asset == BATCH_ASSET {
        return batch.ok_or(Error::ContextPoisoned)?.prefix.launch(*index, *shape, stream, args);
    }
    modules.get(*asset).ok_or(Error::InvalidQwenShape)?.launch(*index, *shape, stream, args)
}

/// Launch a batched tail command.
pub(super) fn launch_tail_batch(
    batch: Option<&CheckBatchModules>,
    stream: usize,
    command: &mut FullCommand,
) -> Result<()> {
    batch.ok_or(Error::ContextPoisoned)?.tail.launch(command.index, command.shape, stream, &mut command.args)
}

/// Does the tail command launch a batch?
pub(super) fn is_tail_batch(command: &FullCommand) -> bool {
    command.asset == BATCH_ASSET
}

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
mod tests;
