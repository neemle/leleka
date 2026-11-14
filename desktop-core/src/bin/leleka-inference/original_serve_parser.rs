//! The state of one pass over the Original-serve options.

use super::{
    BACKEND_MODE_FLAG, EXECUTION_FLAGS, EXPERT_SOURCE_FLAG, Fault, KV_FLAG, KV_RESIDENT_FLAG, MTP_RT_DIR_FLAG,
    ORIGINAL_PREFILL_CAPACITY_FLAG, OriginalServeMode, OriginalServeOptions, PREFIX_CACHE_BLOCK_FLAG,
    PREFIX_CACHE_MIB_FLAG, PREFIX_CACHE_TAIL_FLAG, PROMPT_CACHE_EVERY_FLAG, PROMPT_CACHE_FLAG, PROMPT_CACHE_ROOT_FLAG,
    PUBLIC_EVALUATION_OUTPUT_FLAG, PathBuf, SPEC_MIN_P_FLAG, TURN_TOKEN_FLAG,
};

type OptionValue<'a> = Result<&'a str, Fault>;

/// The state of one pass over the arguments: the parsed options, the flags already seen, the rest.
pub(super) struct OriginalServeParser {
    mode: Option<OriginalServeMode>,
    options: OriginalServeOptions,
    seen: Vec<&'static str>,
    ordinary: Vec<String>,
}

impl OriginalServeParser {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            mode: None,
            options: OriginalServeOptions::default(),
            seen: Vec::new(),
            ordinary: Vec::with_capacity(capacity),
        }
    }

    /// Handle the group at `offset` and return where the next one starts.
    pub(super) fn consume(&mut self, args: &[String], offset: usize) -> Result<usize, Fault> {
        let flag = args[offset].as_str();
        let value = args
            .get(offset + 1)
            .map(String::as_str)
            .ok_or("original_serve_option_value_required");
        if self.apply_option(flag, value)? {
            return Ok(offset + 2);
        }
        if flag == PUBLIC_EVALUATION_OUTPUT_FLAG {
            return self.pass_through(args, offset, 2, "public_evaluation_output_required");
        }
        if EXECUTION_FLAGS.contains(&flag) {
            self.ordinary.push(args[offset].clone());
            return Ok(offset + 1);
        }
        self.pass_through(args, offset, 4, "invalid_operator_source_pairs")
    }

    /// Keep `width` items from `offset` for the later parsers.
    fn pass_through(
        &mut self,
        args: &[String],
        offset: usize,
        width: usize,
        fault: Fault,
    ) -> Result<usize, Fault> {
        let end = offset.checked_add(width).ok_or(fault)?;
        self.ordinary
            .extend_from_slice(args.get(offset..end).ok_or(fault)?);
        Ok(end)
    }

    pub(super) fn finish(
        mut self,
    ) -> (Option<OriginalServeMode>, OriginalServeOptions, Vec<String>) {
        if let Some(mode) = self.mode {
            self.options.mode = mode;
        }
        (self.mode, self.options, self.ordinary)
    }

    /// Whether `flag` is an Original-serve option (its value is applied); a repeat is refused.
    fn apply_option(&mut self, flag: &str, value: OptionValue<'_>) -> Result<bool, Fault> {
        Ok(self.apply_engine_option(flag, value)?
            || self.apply_cache_option(flag, value)?
            || self.apply_prefix_option(flag, value)?)
    }

    /// Refuse the second use of a flag.
    fn first_use(&mut self, flag: &'static str, fault: Fault) -> Result<(), Fault> {
        if self.seen.contains(&flag) {
            return Err(fault);
        }
        self.seen.push(flag);
        Ok(())
    }

    fn apply_engine_option(&mut self, flag: &str, value: OptionValue<'_>) -> Result<bool, Fault> {
        let applied = match flag {
            BACKEND_MODE_FLAG => self.backend_mode(value),
            ORIGINAL_PREFILL_CAPACITY_FLAG => self.prefill_capacity(value),
            MTP_RT_DIR_FLAG => self.mtp_directory(value),
            SPEC_MIN_P_FLAG => self.spec_min_p(value),
            KV_FLAG => self.kv_format(value),
            KV_RESIDENT_FLAG => self.kv_resident(value),
            EXPERT_SOURCE_FLAG => self.expert_source(value),
            _ => return Ok(false),
        };
        applied.map(|()| true)
    }

    fn apply_cache_option(&mut self, flag: &str, value: OptionValue<'_>) -> Result<bool, Fault> {
        let applied = match flag {
            PROMPT_CACHE_FLAG => self.prompt_cache(value),
            PROMPT_CACHE_EVERY_FLAG => self.prompt_cache_every(value),
            PROMPT_CACHE_ROOT_FLAG => self.prompt_cache_root(value),
            TURN_TOKEN_FLAG => self.turn_token(value),
            _ => return Ok(false),
        };
        applied.map(|()| true)
    }

    fn apply_prefix_option(&mut self, flag: &str, value: OptionValue<'_>) -> Result<bool, Fault> {
        let applied = match flag {
            PREFIX_CACHE_MIB_FLAG => self.prefix_cache_budget(value),
            PREFIX_CACHE_TAIL_FLAG => self.prefix_cache_tail(value),
            PREFIX_CACHE_BLOCK_FLAG => self.prefix_cache_block(value),
            _ => return Ok(false),
        };
        applied.map(|()| true)
    }

    fn backend_mode(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(BACKEND_MODE_FLAG, "duplicate_backend_mode")?;
        self.mode = Some(OriginalServeMode::parse(value?).ok_or("invalid_backend_mode")?);
        Ok(())
    }

    fn prefill_capacity(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        let flag = ORIGINAL_PREFILL_CAPACITY_FLAG;
        self.first_use(flag, "duplicate_original_prefill_capacity")?;
        let capacity = value?.parse();
        self.options.prefill_capacity =
            Some(capacity.map_err(|_| "invalid_original_prefill_capacity")?);
        Ok(())
    }

    fn mtp_directory(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(MTP_RT_DIR_FLAG, "duplicate_mtp_rt_dir")?;
        self.options.mtp_rt_directory = Some(PathBuf::from(value?));
        Ok(())
    }

    fn spec_min_p(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(SPEC_MIN_P_FLAG, "duplicate_spec_min_p")?;
        self.options.spec_min_p = value?.parse().map_err(|_| "invalid_spec_min_p")?;
        Ok(())
    }

    fn kv_format(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(KV_FLAG, "duplicate_kv")?;
        let format = leleka_runtime::memory_plan::KvFormat::parse_cli(value?);
        self.options.kv_format = Some(format.ok_or("invalid_kv")?);
        Ok(())
    }

    fn kv_resident(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(KV_RESIDENT_FLAG, "duplicate_kv_resident")?;
        self.options.kv_resident = Some(value?.parse().map_err(|_| "invalid_kv_resident")?);
        Ok(())
    }

    fn expert_source(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(EXPERT_SOURCE_FLAG, "duplicate_expert_source")?;
        let source = leleka_runtime::backend::ExpertSource::parse(value?);
        self.options.expert_source = source.ok_or("invalid_expert_source")?;
        Ok(())
    }

    fn prompt_cache(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(PROMPT_CACHE_FLAG, "duplicate_prompt_cache")?;
        self.options.prompt_cache = value?.parse().map_err(|_| "invalid_prompt_cache")?;
        Ok(())
    }

    fn prompt_cache_every(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(PROMPT_CACHE_EVERY_FLAG, "duplicate_prompt_cache_every")?;
        let every = value?.parse();
        self.options.prompt_cache_every = every.map_err(|_| "invalid_prompt_cache_every")?;
        Ok(())
    }

    fn prompt_cache_root(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(PROMPT_CACHE_ROOT_FLAG, "duplicate_prompt_cache_root")?;
        let root = value?.parse();
        self.options.prompt_cache_root = root.map_err(|_| "invalid_prompt_cache_root")?;
        Ok(())
    }

    fn turn_token(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(TURN_TOKEN_FLAG, "duplicate_turn_token")?;
        let id: i64 = value?.parse().map_err(|_| "invalid_turn_token")?;
        self.options.turn_token = if id < 0 {
            None
        } else {
            Some(u32::try_from(id).map_err(|_| "invalid_turn_token")?)
        };
        Ok(())
    }

    fn prefix_cache_budget(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(PREFIX_CACHE_MIB_FLAG, "duplicate_prefix_cache_mib")?;
        let budget = leleka_runtime::prefix_cache::budget::parse_mib(value?)?;
        let cache = self
            .options
            .prefix_cache
            .get_or_insert_with(Default::default);
        cache.budget_bytes = budget;
        Ok(())
    }

    fn prefix_cache_tail(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(PREFIX_CACHE_TAIL_FLAG, "duplicate_prefix_cache_tail")?;
        let tail = leleka_runtime::backend::PrefixTail::parse(value?);
        let cache = self
            .options
            .prefix_cache
            .get_or_insert_with(Default::default);
        cache.tail = tail.ok_or("invalid_prefix_cache_tail")?;
        Ok(())
    }

    fn prefix_cache_block(&mut self, value: OptionValue<'_>) -> Result<(), Fault> {
        self.first_use(PREFIX_CACHE_BLOCK_FLAG, "duplicate_prefix_cache_block")?;
        let cache = self
            .options
            .prefix_cache
            .get_or_insert_with(Default::default);
        cache.block_tokens = value?.parse().map_err(|_| "invalid_prefix_cache_block")?;
        Ok(())
    }
}
