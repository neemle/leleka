//! The Original-serve options.

use super::*;

/// The Original-serve options. Consumed first, at tuple boundaries only: the known one-item execution
/// flags and the fixture output pair are skipped as the later parsers read them, every other group is an
/// opaque four-item source tuple, so no operand is ever scanned for a flag.
pub(super) fn operator_original_serve(
    args: &[String],
) -> Result<(Option<OriginalServeMode>, OriginalServeOptions, Vec<String>), &'static str> {
    let mut mode = None;
    let mut options = OriginalServeOptions::default();
    let (mut capacity, mut directory, mut floor) = (false, false, false);
    let (mut kv, mut kv_resident) = (false, false);
    let (mut cache, mut every, mut root, mut turn) = (false, false, false, false);
    let mut expert_source = false;
    let (mut prefix_mib, mut prefix_block, mut prefix_tail) = (false, false, false);
    let mut ordinary = Vec::with_capacity(args.len());
    let mut offset = 0usize;
    while offset < args.len() {
        let flag = args[offset].as_str();
        let value = || {
            args.get(offset + 1)
                .map(String::as_str)
                .ok_or("original_serve_option_value_required")
        };
        if flag == BACKEND_MODE_FLAG {
            if mode.is_some() {
                return Err("duplicate_backend_mode");
            }
            mode = Some(OriginalServeMode::parse(value()?).ok_or("invalid_backend_mode")?);
            offset += 2;
        } else if flag == ORIGINAL_PREFILL_CAPACITY_FLAG {
            if std::mem::replace(&mut capacity, true) {
                return Err("duplicate_original_prefill_capacity");
            }
            options.prefill_capacity = Some(
                value()?
                    .parse()
                    .map_err(|_| "invalid_original_prefill_capacity")?,
            );
            offset += 2;
        } else if flag == MTP_RT_DIR_FLAG {
            if std::mem::replace(&mut directory, true) {
                return Err("duplicate_mtp_rt_dir");
            }
            options.mtp_rt_directory = Some(PathBuf::from(value()?));
            offset += 2;
        } else if flag == SPEC_MIN_P_FLAG {
            if std::mem::replace(&mut floor, true) {
                return Err("duplicate_spec_min_p");
            }
            options.spec_min_p = value()?.parse().map_err(|_| "invalid_spec_min_p")?;
            offset += 2;
        } else if flag == KV_FLAG {
            if std::mem::replace(&mut kv, true) {
                return Err("duplicate_kv");
            }
            options.kv_format = Some(
                leleka_runtime::memory_plan::KvFormat::parse_cli(value()?).ok_or("invalid_kv")?,
            );
            offset += 2;
        } else if flag == KV_RESIDENT_FLAG {
            if std::mem::replace(&mut kv_resident, true) {
                return Err("duplicate_kv_resident");
            }
            options.kv_resident = Some(value()?.parse().map_err(|_| "invalid_kv_resident")?);
            offset += 2;
        } else if flag == PROMPT_CACHE_FLAG {
            if std::mem::replace(&mut cache, true) {
                return Err("duplicate_prompt_cache");
            }
            options.prompt_cache = value()?.parse().map_err(|_| "invalid_prompt_cache")?;
            offset += 2;
        } else if flag == PROMPT_CACHE_EVERY_FLAG {
            if std::mem::replace(&mut every, true) {
                return Err("duplicate_prompt_cache_every");
            }
            options.prompt_cache_every =
                value()?.parse().map_err(|_| "invalid_prompt_cache_every")?;
            offset += 2;
        } else if flag == PROMPT_CACHE_ROOT_FLAG {
            if std::mem::replace(&mut root, true) {
                return Err("duplicate_prompt_cache_root");
            }
            options.prompt_cache_root =
                value()?.parse().map_err(|_| "invalid_prompt_cache_root")?;
            offset += 2;
        } else if flag == TURN_TOKEN_FLAG {
            if std::mem::replace(&mut turn, true) {
                return Err("duplicate_turn_token");
            }
            let id: i64 = value()?.parse().map_err(|_| "invalid_turn_token")?;
            options.turn_token = if id < 0 {
                None
            } else {
                Some(u32::try_from(id).map_err(|_| "invalid_turn_token")?)
            };
            offset += 2;
        } else if flag == PREFIX_CACHE_MIB_FLAG {
            if std::mem::replace(&mut prefix_mib, true) {
                return Err("duplicate_prefix_cache_mib");
            }
            let budget = leleka_runtime::prefix_cache::budget::parse_mib(value()?)?;
            options
                .prefix_cache
                .get_or_insert_with(Default::default)
                .budget_bytes = budget;
            offset += 2;
        } else if flag == PREFIX_CACHE_TAIL_FLAG {
            if std::mem::replace(&mut prefix_tail, true) {
                return Err("duplicate_prefix_cache_tail");
            }
            options
                .prefix_cache
                .get_or_insert_with(Default::default)
                .tail = leleka_runtime::backend::PrefixTail::parse(value()?)
                .ok_or("invalid_prefix_cache_tail")?;
            offset += 2;
        } else if flag == PREFIX_CACHE_BLOCK_FLAG {
            if std::mem::replace(&mut prefix_block, true) {
                return Err("duplicate_prefix_cache_block");
            }
            options
                .prefix_cache
                .get_or_insert_with(Default::default)
                .block_tokens = value()?.parse().map_err(|_| "invalid_prefix_cache_block")?;
            offset += 2;
        } else if flag == EXPERT_SOURCE_FLAG {
            if std::mem::replace(&mut expert_source, true) {
                return Err("duplicate_expert_source");
            }
            options.expert_source = leleka_runtime::backend::ExpertSource::parse(value()?)
                .ok_or("invalid_expert_source")?;
            offset += 2;
        } else if flag == PUBLIC_EVALUATION_OUTPUT_FLAG {
            let end = offset
                .checked_add(2)
                .ok_or("public_evaluation_output_required")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("public_evaluation_output_required")?,
            );
            offset = end;
        } else if EXECUTION_FLAGS.contains(&flag) {
            ordinary.push(args[offset].clone());
            offset += 1;
        } else {
            let end = offset
                .checked_add(4)
                .ok_or("invalid_operator_source_pairs")?;
            ordinary.extend_from_slice(
                args.get(offset..end)
                    .ok_or("invalid_operator_source_pairs")?,
            );
            offset = end;
        }
    }
    if let Some(mode) = mode {
        options.mode = mode;
    }
    Ok((mode, options, ordinary))
}

#[cfg(test)]
mod original_serve_operator_tests {
    use super::*;
    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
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
        let (_, options, rest) = operator_original_serve(&args(&[
            "--expert-source",
            "mapped",
            "--kar-archive-file",
            "/a.kar",
            "--kar-provenance",
            "/a.json",
        ]))
        .unwrap();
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
        for bad in [
            args(&["--expert-source"]),
            args(&["--expert-source", "copy"]),
            args(&["--expert-source", "mapped", "--expert-source", "resident"]),
        ] {
            assert!(operator_original_serve(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_four_options_are_consumed_and_everything_else_passes_through_unchanged() {
        let input = args(&[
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
        ]);
        let (mode, options, rest) = operator_original_serve(&input).unwrap();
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
        assert_eq!(
            rest,
            args(&[
                OPTIMIZED_FLAG,
                "--kar-archive",
                "/sanitized/a",
                "--kar-staging",
                "/sanitized/s",
                PUBLIC_EVALUATION_OUTPUT_FLAG,
                "/sanitized/out"
            ])
        );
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
