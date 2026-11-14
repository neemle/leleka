//! Linux CUDA inference process. Operator-owned artifact paths never enter RPCs.
use leleka_runtime::backend::{
    InheritedKarArchive, NativeBackendConfig, spawn_backend_observed,
    spawn_backend_observed_native_integer_iq3_windowed256_retained_gr,
    spawn_backend_observed_resident_mmq, spawn_backend_observed_windowed256_retained_gr,
};
use std::{net::SocketAddr, path::PathBuf};
use strata_desktop_core::runtime_rpc::RuntimeServer;
use strata_desktop_core::evaluation_measurement;

const HELP: &str = concat!(
    "leleka-inference --listen IP:PORT --token-env NAME --shard0 PATH --shard1 PATH --gpu ",
    "ORDINAL --gpu-budget BYTES --context-tokens COUNT [--kar-archive PATH --kar-staging PATH | ",
    "--kar-archive-fd N --kar-provenance PATH] [--mtp-pack PATH --mtp-staging PATH]",
);

type Failure = Box<dyn std::error::Error>;

/// The seven `--flag VALUE` pairs every start carries, in this order.
struct BaseArguments<'a> {
    address: &'a str,
    token_env: &'a str,
    shard0: &'a str,
    shard1: &'a str,
    gpu: &'a str,
    budget: &'a str,
    context: &'a str,
}

const BASE_FLAGS: [&str; 7] = [
    "--listen",
    "--token-env",
    "--shard0",
    "--shard1",
    "--gpu",
    "--gpu-budget",
    "--context-tokens",
];

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.as_slice() == ["--help"] {
        println!("{HELP}");
        return Ok(());
    }
    if args.len() < 14 {
        return Err("invalid_inference_arguments".into());
    }
    let (base, extra) = args.split_at(14);
    let sources = operator_sources_with_inherited(extra)?;
    let base = base_arguments(base)?;
    let address = listen_address(base.address)?;
    let token = runtime_credential(base.token_env)?;
    let config = native_config(&base, sources)?;
    let backend = spawn_observed(config)?;
    serve(backend, token, address).await
}

fn flags_in_order(base: &[String]) -> bool {
    let flags = BASE_FLAGS.iter().enumerate();
    base.len() == 14
        && flags
            .into_iter()
            .all(|(index, flag)| base[2 * index] == *flag)
}

fn base_arguments(base: &[String]) -> Result<BaseArguments<'_>, Failure> {
    if !flags_in_order(base) {
        return Err("invalid_inference_arguments".into());
    }
    Ok(BaseArguments {
        address: &base[1],
        token_env: &base[3],
        shard0: &base[5],
        shard1: &base[7],
        gpu: &base[9],
        budget: &base[11],
        context: &base[13],
    })
}

fn listen_address(text: &str) -> Result<SocketAddr, Failure> {
    let address: SocketAddr = text.parse().map_err(|_| "invalid_runtime_endpoint")?;
    if !address.ip().is_loopback() {
        return Err("loopback_required".into());
    }
    Ok(address)
}

/// The runtime credential, read from the environment variable `name`.
fn runtime_credential(name: &str) -> Result<String, Failure> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return Err("invalid_token_environment_name".into());
    }
    let token = strata_desktop_core::env_settings::credential(name).ok_or("missing_runtime_credential")?;
    if !(32..=4096).contains(&token.len()) || !token.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
        return Err("invalid_runtime_credential".into());
    }
    Ok(token)
}

fn native_config(
    base: &BaseArguments<'_>,
    sources: OperatorSources,
) -> Result<NativeBackendConfig, Failure> {
    Ok(NativeBackendConfig {
        shard0: PathBuf::from(base.shard0),
        shard1: PathBuf::from(base.shard1),
        gpu_device_ordinal: base.gpu.parse().map_err(|_| "invalid_gpu_ordinal")?,
        gpu_budget_bytes: base.budget.parse().map_err(|_| "invalid_gpu_budget")?,
        context_tokens: base.context.parse().map_err(|_| "invalid_context_bound")?,
        kar_ple_source: sources.kar,
        kar_ple_inherited: sources
            .inherited
            .map(|(fd, provenance)| InheritedKarArchive::open(fd, provenance))
            .transpose()?,
        mtp_source: sources.mtp,
        kar_expert_source: None,
        experimental: Default::default(),
    })
}

/// Start the engine with the observer of the evaluation policy named by the environment.
fn spawn_observed(
    config: NativeBackendConfig,
) -> Result<Box<dyn leleka_backend_api::Backend>, Failure> {
    let policy = evaluation_measurement::EvaluationPolicy::from_environment()?;
    let observer = evaluation_measurement::observer(policy)?;
    let backend = match policy {
        evaluation_measurement::EvaluationPolicy::Native => {
            spawn_backend_observed(config, observer)
        }
        evaluation_measurement::EvaluationPolicy::ResidentMmq => {
            spawn_backend_observed_resident_mmq(config, observer)
        }
        evaluation_measurement::EvaluationPolicy::Windowed256RetainedGr => {
            spawn_backend_observed_windowed256_retained_gr(config, observer)
        }
        evaluation_measurement::EvaluationPolicy::NativeIntegerIq3Windowed256RetainedGr => {
            spawn_backend_observed_native_integer_iq3_windowed256_retained_gr(config, observer)
        }
    };
    Ok(backend.map_err(|_| "runtime_startup_failed")?)
}

async fn serve(
    backend: Box<dyn leleka_backend_api::Backend>,
    token: String,
    address: SocketAddr,
) -> Result<(), Failure> {
    let server = RuntimeServer::new(backend, token)?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    // Transport starts closed for model admission. Loading is an explicit typed
    // lifecycle command; successful configuration parsing is never model ready.
    server
        .serve(listener, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

type OperatorSource = Option<(PathBuf, PathBuf)>;

#[derive(Debug, PartialEq)]
struct OperatorSources {
    kar: OperatorSource,
    mtp: OperatorSource,
    inherited: Option<(u32, PathBuf)>,
}

fn operator_sources_with_inherited(args: &[String]) -> Result<OperatorSources, &'static str> {
    if !args.len().is_multiple_of(4) {
        return Err("invalid_operator_source_pairs");
    }
    let mut inherited = None;
    let mut ordinary = Vec::with_capacity(args.len());
    for pair in args.as_chunks::<4>().0 {
        if pair[0] == "--kar-archive-fd" {
            inherited = Some(inherited_pair(pair, inherited.is_some())?);
        } else {
            ordinary.extend_from_slice(pair);
        }
    }
    let (kar, mtp) = operator_sources(&ordinary)?;
    if kar.is_some() && inherited.is_some() {
        return Err("conflicting_kar_sources");
    }
    Ok(OperatorSources {
        kar,
        mtp,
        inherited,
    })
}

/// `--kar-archive-fd N --kar-provenance PATH`: a descriptor in 3..=1048576 and the provenance path.
fn inherited_pair(pair: &[String; 4], taken: bool) -> Result<(u32, PathBuf), &'static str> {
    const FAULT: &str = "invalid_inherited_kar_arguments";
    if taken
        || pair[2] != "--kar-provenance"
        || pair[1].is_empty()
        || !pair[1].bytes().all(|b| b.is_ascii_digit())
        || pair[3].is_empty()
    {
        return Err(FAULT);
    }
    let fd: u32 = pair[1].parse().map_err(|_| FAULT)?;
    if !(3..=1_048_576).contains(&fd) {
        return Err(FAULT);
    }
    Ok((fd, PathBuf::from(&pair[3])))
}

fn operator_sources(args: &[String]) -> Result<(OperatorSource, OperatorSource), &'static str> {
    let mut kar = None;
    let mut mtp = None;
    if !args.len().is_multiple_of(4) {
        return Err("invalid_operator_source_pairs");
    }
    for pair in args.as_chunks::<4>().0 {
        match pair[0].as_str() {
            "--kar-archive" if kar.is_none() => kar = kar_source(pair)?,
            "--mtp-pack" if mtp.is_none() && mtp_pair_is_closed(pair) => {
                mtp = Some((PathBuf::from(&pair[1]), PathBuf::from(&pair[3])));
            }
            _ => return Err("invalid_operator_source_pairs"),
        }
    }
    Ok((kar, mtp))
}

/// `--mtp-pack PATH --mtp-staging PATH` with both paths non-empty.
fn mtp_pair_is_closed(pair: &[String; 4]) -> bool {
    pair[2] == "--mtp-staging" && !pair[1].is_empty() && !pair[3].is_empty()
}

fn kar_source(args: &[String]) -> Result<Option<(PathBuf, PathBuf)>, &'static str> {
    match args {
        [] => Ok(None),
        [archive_flag, archive, staging_flag, staging]
            if archive_flag == "--kar-archive"
                && staging_flag == "--kar-staging"
                && !archive.is_empty()
                && !staging.is_empty() =>
        {
            Ok(Some((PathBuf::from(archive), PathBuf::from(staging))))
        }
        _ => Err("invalid_kar_operator_arguments"),
    }
}

#[cfg(test)]
mod inherited_source_tests {
    use super::*;

    fn inherited_fd() -> [String; 4] {
        ["--kar-archive-fd", "9", "--kar-provenance", "proof.json"].map(String::from)
    }

    fn mtp_pair() -> [String; 4] {
        ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from)
    }

    fn joined(first: &[String], second: &[String]) -> Vec<String> {
        first.iter().chain(second).cloned().collect()
    }

    fn assert_either_order_keeps_mtp_independent(inherited: &[String], mtp: &[String]) {
        let expected = OperatorSources {
            kar: None,
            mtp: Some(("pack".into(), "private".into())),
            inherited: Some((9, "proof.json".into())),
        };
        for args in [joined(inherited, mtp), joined(mtp, inherited)] {
            assert_eq!(operator_sources_with_inherited(&args).unwrap(), expected);
        }
    }

    fn assert_exclusive(inherited: &[String]) {
        let kar = ["--kar-archive", "archive", "--kar-staging", "private"].map(String::from);
        assert!(operator_sources_with_inherited(&joined(inherited, &kar)).is_err());
        assert!(operator_sources_with_inherited(&joined(inherited, inherited)).is_err());
    }

    fn assert_descriptor_bounded(inherited: &[String; 4]) {
        for fd in ["", "0", "1", "2", "-3", "+9", " 9", "1048577", "4294967296"] {
            let mut invalid = inherited.clone();
            invalid[1] = fd.into();
            assert!(operator_sources_with_inherited(&invalid).is_err());
        }
    }

    fn assert_malformed_refused(inherited: &[String; 4]) {
        for length in [1, 2, 3] {
            assert!(operator_sources_with_inherited(&inherited[..length]).is_err());
        }
        let mut invalid = inherited.clone();
        invalid[2] = "--kar-staging".into();
        assert!(operator_sources_with_inherited(&invalid).is_err());
        invalid[2] = "--kar-provenance".into();
        invalid[3].clear();
        assert!(operator_sources_with_inherited(&invalid).is_err());
    }

    #[test]
    fn inherited_kar_pair_is_bounded_exclusive_and_keeps_mtp_independent() {
        let inherited = inherited_fd();
        assert_either_order_keeps_mtp_independent(&inherited, &mtp_pair());
        assert_exclusive(&inherited);
        assert_descriptor_bounded(&inherited);
        assert_malformed_refused(&inherited);
        assert_eq!(
            operator_sources_with_inherited(&[]).unwrap(),
            OperatorSources {
                kar: None,
                mtp: None,
                inherited: None,
            }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mtp_operator_pairs_are_distinct_closed_and_nonselecting() {
        let mtp = ["--mtp-pack", "pack", "--mtp-staging", "private"].map(String::from);
        let kar = ["--kar-archive", "archive", "--kar-staging", "kar-private"].map(String::from);
        assert_eq!(
            operator_sources(&mtp).unwrap(),
            (None, Some(("pack".into(), "private".into())))
        );
        for args in [
            mtp.iter().chain(&kar).cloned().collect::<Vec<_>>(),
            kar.iter().chain(&mtp).cloned().collect(),
        ] {
            assert_eq!(
                operator_sources(&args).unwrap(),
                (
                    Some(("archive".into(), "kar-private".into())),
                    Some(("pack".into(), "private".into()))
                )
            );
        }
        assert!(operator_sources(&mtp.iter().chain(&mtp).cloned().collect::<Vec<_>>()).is_err());
        for length in [1, 2, 3] {
            assert!(operator_sources(&mtp[..length]).is_err());
        }
        let mut wrong = mtp;
        wrong[2] = "--kar-staging".into();
        assert!(operator_sources(&wrong).is_err());
        wrong[2] = "--mtp-staging".into();
        wrong[3].clear();
        assert!(operator_sources(&wrong).is_err());
    }
    #[test]
    fn kar_operator_paths_are_paired_and_never_select_a_load_mode() {
        assert_eq!(kar_source(&[]).unwrap(), None);
        let args = ["--kar-archive", "synthetic.kar", "--kar-staging", "private"].map(String::from);
        assert_eq!(
            kar_source(&args).unwrap(),
            Some(("synthetic.kar".into(), "private".into()))
        );
        for length in [1, 2, 3] {
            assert!(kar_source(&args[..length]).is_err());
        }
        let mut wrong = args;
        wrong[2] = "--request-path".into();
        assert!(kar_source(&wrong).is_err());
        wrong[2] = "--kar-staging".into();
        wrong[3].clear();
        assert!(kar_source(&wrong).is_err());
    }
}
