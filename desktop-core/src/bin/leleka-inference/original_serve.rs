//! The Original-serve options.

use super::{OriginalServeMode, OriginalServeOptions, OriginalServeParser};
#[cfg(test)]
use super::{BACKEND_MODE_FLAG, OPTIMIZED_FLAG, PUBLIC_EVALUATION_OUTPUT_FLAG, PathBuf};

pub(super) type Fault = &'static str;

/// The Original-serve options. Consumed first, at tuple boundaries only: the known one-item execution
/// flags and the fixture output pair are skipped as the later parsers read them, every other group is an
/// opaque four-item source tuple, so no operand is ever scanned for a flag.
pub(super) fn operator_original_serve(
    args: &[String],
) -> Result<(Option<OriginalServeMode>, OriginalServeOptions, Vec<String>), Fault> {
    let mut parser = OriginalServeParser::new(args.len());
    let mut offset = 0usize;
    while offset < args.len() {
        offset = parser.consume(args, offset)?;
    }
    Ok(parser.finish())
}

#[cfg(test)]
mod original_serve_operator_tests {
    use super::*;
    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn mapped_source_flags() -> Vec<String> {
        args(&[
            "--expert-source",
            "mapped",
            "--kar-archive-file",
            "/a.kar",
            "--kar-provenance",
            "/a.json",
        ])
    }

    fn consumed_options_input() -> Vec<String> {
        args(&[
            "--backend-mode",
            "original",
            "--original-prefill-capacity",
            "1024",
            "--mtp-rt-dir",
            "/sanitized/mtp",
            "--spec-min-p",
            "0.25",
            "--prompt-cache",
            "6",
            "--prompt-cache-every",
            "4096",
            "--prompt-cache-root",
            "1024",
            "--turn-token",
            "-1",
            OPTIMIZED_FLAG,
            "--kar-archive",
            "/sanitized/a",
            "--kar-staging",
            "/sanitized/s",
            PUBLIC_EVALUATION_OUTPUT_FLAG,
            "/sanitized/out",
        ])
    }

    fn passed_through() -> Vec<String> {
        args(&[
            OPTIMIZED_FLAG,
            "--kar-archive",
            "/sanitized/a",
            "--kar-staging",
            "/sanitized/s",
            PUBLIC_EVALUATION_OUTPUT_FLAG,
            "/sanitized/out",
        ])
    }

    fn assert_bad_expert_sources_refused() {
        for bad in [
            args(&["--expert-source"]),
            args(&["--expert-source", "copy"]),
            args(&["--expert-source", "mapped", "--expert-source", "resident"]),
        ] {
            assert!(operator_original_serve(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn expert_source_is_resident_by_default_and_mapped_on_request() {
        let (_, options, rest) = operator_original_serve(&args(&[])).unwrap();
        // Windows offers only the mapped form, so it is also the default there.
        assert_eq!(
            options.expert_source,
            if cfg!(windows) {
                leleka_runtime::backend::ExpertSource::Mapped
            } else {
                leleka_runtime::backend::ExpertSource::Resident
            }
        );
        assert!(rest.is_empty());
        let (_, options, rest) = operator_original_serve(&mapped_source_flags()).unwrap();
        assert_eq!(
            options.expert_source,
            leleka_runtime::backend::ExpertSource::Mapped
        );
        assert_eq!(
            rest,
            args(&[
                "--kar-archive-file",
                "/a.kar",
                "--kar-provenance",
                "/a.json"
            ])
        );
        assert_bad_expert_sources_refused();
    }

    #[test]
    fn the_four_options_are_consumed_and_everything_else_passes_through_unchanged() {
        let (mode, options, rest) = operator_original_serve(&consumed_options_input()).unwrap();
        assert_eq!(mode, Some(OriginalServeMode::Original));
        assert_eq!(options.mode, OriginalServeMode::Original);
        assert_eq!(options.prefill_capacity, Some(1024));
        assert_eq!(
            options.mtp_rt_directory,
            Some(PathBuf::from("/sanitized/mtp"))
        );
        assert_eq!(options.spec_min_p, 0.25);
        assert_eq!(
            (
                options.prompt_cache,
                options.prompt_cache_every,
                options.prompt_cache_root,
                options.turn_token
            ),
            (6, 4096, 1024, None)
        );
        assert_eq!(rest, passed_through());
    }

    #[test]
    fn kv_format_and_resident_window_are_consumed() {
        let (_, options, rest) =
            operator_original_serve(&args(&["--kv", "int8", "--kv-resident", "20480"])).unwrap();
        assert_eq!(
            options.kv_format,
            Some(leleka_runtime::memory_plan::KvFormat::Int8)
        );
        assert_eq!(options.kv_resident, Some(20_480));
        assert!(rest.is_empty());
        // parsed here, refused by the stack (no sealed owner): the Original spellings
        let (_, options, _) = operator_original_serve(&args(&["--kv", "q4"])).unwrap();
        assert_eq!(
            options.kv_format,
            Some(leleka_runtime::memory_plan::KvFormat::Q4_0)
        );
    }

    #[test]
    fn nothing_given_means_no_mode_and_default_options() {
        let (mode, options, rest) = operator_original_serve(&[]).unwrap();
        assert_eq!(mode, None);
        assert_eq!(options.mode, OriginalServeMode::Auto);
        assert!(options.prefill_capacity.is_none() && options.mtp_rt_directory.is_none());
        assert!(rest.is_empty());
    }

    #[test]
    fn operands_are_never_scanned_for_options() {
        // a source operand that spells an option stays an operand of its tuple
        let opaque = args(&[
            "--kar-archive",
            BACKEND_MODE_FLAG,
            "--kar-staging",
            "/sanitized/s",
        ]);
        let (mode, _, rest) = operator_original_serve(&opaque).unwrap();
        assert_eq!(mode, None);
        assert_eq!(rest, opaque);
    }

    #[test]
    fn malformed_and_duplicate_options_are_refused() {
        for bad in [
            args(&["--backend-mode"]),
            args(&["--backend-mode", "fast"]),
            args(&["--backend-mode", "auto", "--backend-mode", "auto"]),
            args(&["--original-prefill-capacity", "many"]),
            args(&[
                "--original-prefill-capacity",
                "1",
                "--original-prefill-capacity",
                "2",
            ]),
            args(&["--spec-min-p", "x"]),
            args(&["--prompt-cache", "-1"]),
            args(&["--prompt-cache", "6", "--prompt-cache", "6"]),
            args(&["--turn-token", "x"]),
            args(&["--mtp-rt-dir"]),
            args(&["--kv", "int4"]),
            args(&["--kv", "int8", "--kv", "int8"]),
            args(&["--kv-resident", "-1"]),
            args(&["--kv-resident", "1", "--kv-resident", "2"]),
            args(&["--unpaired"]),
        ] {
            assert!(operator_original_serve(&bad).is_err(), "{bad:?}");
        }
    }
}
