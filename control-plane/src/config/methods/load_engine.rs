//! The engine section of the config as `Config::read_engine` reads it: the knobs of the main worker, the worker
//! itself, and the pool of extra workers. Same messages, same order as when it was one function.

use super::{Duration, FileConfig, FileEngine, FileExtraWorker, OsString, WorkerConfig, optional_env};

/// The numbers and arguments of the main worker, each already checked against its range.
pub(super) struct Knobs {
    args: Vec<String>,
    startup_timeout_s: u64,
    max_restarts: u32,
    generation_timeout_s: Option<u64>,
    stall_timeout_s: Option<u64>,
    pub(super) idle_unload_s: Option<f64>,
}

fn parsed_env<T: std::str::FromStr>(name: &str) -> Result<Option<T>, crate::BoxError>
where
    T::Err: std::error::Error + 'static,
{
    Ok(optional_env(name)?
        .map(|value| value.parse::<T>())
        .transpose()?)
}

fn args_and_startup_timeout(file: &FileConfig) -> Result<(Vec<String>, u64), crate::BoxError> {
    let args_override = optional_env("STRATA_ENGINE_ARGS_JSON")?
        .map(|value| serde_json::from_str::<Vec<String>>(&value))
        .transpose()?;
    let timeout_override = parsed_env::<u64>("STRATA_STARTUP_TIMEOUT_S")?;
    let configured_args = file.engine.as_ref().map(|engine| engine.args.clone());
    let args = args_override.or(configured_args).unwrap_or_default();
    let startup_timeout_s = timeout_override
        .or_else(|| {
            file.engine
                .as_ref()
                .and_then(|engine| engine.startup_timeout_s)
        })
        .unwrap_or(600);
    if !(1..=3600).contains(&startup_timeout_s) {
        return Err("startup_timeout_s must be between 1 and 3600".into());
    }
    Ok((args, startup_timeout_s))
}

fn restarts_limit(file: &FileConfig) -> Result<u32, crate::BoxError> {
    let max_restarts = parsed_env::<u32>("STRATA_MAX_WORKER_RESTARTS")?
        .or_else(|| file.engine.as_ref().and_then(|engine| engine.max_restarts))
        .unwrap_or(3);
    if max_restarts > 3 {
        return Err("max_restarts must be between 0 and 3".into());
    }
    Ok(max_restarts)
}

fn generation_timeout(file: &FileConfig) -> Result<Option<u64>, crate::BoxError> {
    let generation_timeout_s = parsed_env::<u64>("STRATA_GENERATION_TIMEOUT_S")?.or_else(|| {
        file.engine
            .as_ref()
            .and_then(|engine| engine.generation_timeout_s)
    });
    if generation_timeout_s.is_some_and(|seconds| !(1..=86400).contains(&seconds)) {
        return Err("generation_timeout_s must be between 1 and 86400".into());
    }
    Ok(generation_timeout_s)
}

/// The control vector's arguments follow the configured ones, which must not name its flags.
fn with_control_vector(
    mut args: Vec<String>,
    engine_file: Option<&FileEngine>,
) -> Result<Vec<String>, crate::BoxError> {
    if let Some(vector) = engine_file.and_then(|engine| engine.control_vector.as_ref()) {
        if args
            .iter()
            .any(|arg| arg.starts_with("--control-vector") || arg.starts_with("--cvec-"))
        {
            return Err(concat!(
                "control_vector owns the --control-vector*/--cvec-* arguments; ",
                "remove them from engine args"
            )
            .into());
        }
        args.extend(vector.engine_args()?);
    }
    Ok(args)
}

/// The watchdog and idle settings of the engine block.
fn stall_and_idle(
    engine_file: Option<&FileEngine>,
) -> Result<(Option<u64>, Option<f64>), crate::BoxError> {
    let stall_timeout_s = engine_file.and_then(|engine| engine.stall_timeout_s);
    if stall_timeout_s.is_some_and(|seconds| !(1..=86400).contains(&seconds)) {
        return Err("stall_timeout_s must be between 1 and 86400".into());
    }
    let idle_unload_s = engine_file.and_then(|engine| engine.idle_unload_s);
    if idle_unload_s.is_some_and(|seconds| !seconds.is_finite() || seconds < 0.0) {
        return Err("idle_unload_s must be a non-negative number".into());
    }
    Ok((stall_timeout_s, idle_unload_s))
}

pub(super) fn read_knobs(file: &FileConfig) -> Result<Knobs, crate::BoxError> {
    let (args, startup_timeout_s) = args_and_startup_timeout(file)?;
    let max_restarts = restarts_limit(file)?;
    let generation_timeout_s = generation_timeout(file)?;
    let engine_file = file.engine.as_ref();
    let args = with_control_vector(args, engine_file)?;
    let (stall_timeout_s, idle_unload_s) = stall_and_idle(engine_file)?;
    Ok(Knobs {
        args,
        startup_timeout_s,
        max_restarts,
        generation_timeout_s,
        stall_timeout_s,
        idle_unload_s,
    })
}

fn main_worker(
    executable: OsString,
    engine_file: Option<&FileEngine>,
    knobs: Knobs,
) -> WorkerConfig {
    WorkerConfig {
        executable,
        cuda_memory: None,
        args: knobs.args,
        startup_timeout: Duration::from_secs(knobs.startup_timeout_s),
        generation_timeout: knobs.generation_timeout_s.map(Duration::from_secs),
        max_restarts: knobs.max_restarts,
        lazy: engine_file.is_some_and(|engine| engine.lazy_load),
        stall_timeout: knobs.stall_timeout_s.map(Duration::from_secs),
        before_load: engine_file.and_then(|engine| engine.before_load.clone()),
        min_free_vram_mib: engine_file
            .and_then(|engine| engine.min_free_vram_mib)
            .unwrap_or(0),
        vision: None,
    }
}

/// The main worker: none without an executable (and then without arguments), never an empty executable.
pub(super) fn build_worker(
    executable: Option<OsString>,
    engine_file: Option<&FileEngine>,
    knobs: Knobs,
) -> Result<Option<WorkerConfig>, crate::BoxError> {
    match executable {
        Some(executable) if !executable.is_empty() => {
            Ok(Some(main_worker(executable, engine_file, knobs)))
        }
        Some(_) => Err("engine executable cannot be empty".into()),
        None if !knobs.args.is_empty() => Err("engine args require an executable".into()),
        None => Ok(None),
    }
}

/// The pool dispatcher does not load or unload workers on demand.
fn check_pool_loading(file: &FileConfig) -> Result<(), crate::BoxError> {
    if file.engine.as_ref().is_some_and(|engine| {
        engine.lazy_load || engine.idle_unload_s.is_some_and(|seconds| seconds > 0.0)
    }) {
        return Err(concat!(
            "extra_workers cannot be combined with lazy_load or idle_unload_s: ",
            "the pool dispatcher does not load or unload workers on demand"
        )
        .into());
    }
    Ok(())
}

/// A pool needs stdio engines that load on start: no runtime block, no lazy or idle unload, no vision.
fn check_pool_exclusions(
    file: &FileConfig,
    extra: &[FileExtraWorker],
) -> Result<(), crate::BoxError> {
    if extra.is_empty() {
        return Ok(());
    }
    if file.runtime.is_some() {
        return Err(concat!(
            "extra_workers and runtime are mutually exclusive: the pool feeds stdio engine children, ",
            "a runtime block serves in front of one leleka-inference"
        )
        .into());
    }
    check_pool_loading(file)?;
    if file.vision.is_some() {
        return Err(concat!(
            "extra_workers cannot be combined with vision: ",
            "images are read by the single supervised worker"
        )
        .into());
    }
    Ok(())
}

fn extra_worker(
    main: Option<&WorkerConfig>,
    entry: &FileExtraWorker,
) -> Result<WorkerConfig, crate::BoxError> {
    let Some(main) = main else {
        return Err("extra_workers require an engine executable".into());
    };
    if entry.executable.is_empty() {
        return Err("an extra worker executable cannot be empty".into());
    }
    Ok(WorkerConfig {
        executable: OsString::from(&entry.executable),
        cuda_memory: None,
        args: entry.args.clone(),
        startup_timeout: main.startup_timeout,
        generation_timeout: main.generation_timeout,
        max_restarts: main.max_restarts,
        lazy: false,
        stall_timeout: main.stall_timeout,
        before_load: None,
        min_free_vram_mib: 0,
        vision: None,
    })
}

/// The extra workers share the main worker's timeouts and restart limit.
pub(super) fn extra_workers(
    file: &FileConfig,
    main: Option<&WorkerConfig>,
) -> Result<Vec<WorkerConfig>, crate::BoxError> {
    let extra = file
        .engine
        .as_ref()
        .map(|engine| engine.extra_workers.as_slice())
        .unwrap_or_default();
    check_pool_exclusions(file, extra)?;
    if extra.len() > 7 {
        return Err("at most 7 extra_workers".into());
    }
    extra
        .iter()
        .map(|entry| extra_worker(main, entry))
        .collect()
}
