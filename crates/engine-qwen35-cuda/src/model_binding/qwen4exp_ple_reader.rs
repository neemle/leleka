//! Batched, asynchronous PLE row reads for the native input path.
//!
//! The 26.8 GiB per-layer n-gram table stays on SSD. The 16 rows of a token are
//! derived from the token and its predecessors alone, so they are issued before
//! the embedding row is read and collected when the input stage needs them.
//! Rows, their bytes and their decoding are exactly those of `ple_row`; any
//! condition that prevents opening the reader falls back to that synchronous
//! path, which stays the oracle.

use super::{
    GlobalRole, InputBindingError, InputResult, ModelBinding, PLE_ROW_VALUES, PLE_ROWS, TensorRole,
    decode,
};
use crate::settings::EnvSource;
use leleka_model_format::ple_reader::{PleReader, PleReaderConfig, Ticket};
use std::time::Duration;

const ROW_BYTES: usize = 90;
const HEADS: usize = 16;

/// Reader configuration, from `LELEKA_PLE_*` / `LELEKA_SSD_KEEPALIVE*`. A set
/// but unparsable or out-of-range value is refused, never defaulted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PlePolicy {
    pub enabled: bool,
    pub cache_rows: u64,
    pub max_inflight: usize,
    pub inline: bool,
    pub keepalive: Duration,
    pub keepalive_window: Duration,
    pub direct: bool,
}

impl PlePolicy {
    pub(super) fn from_values(get: impl Fn(&str) -> Option<String>) -> InputResult<Self> {
        fn number(
            get: &impl Fn(&str) -> Option<String>,
            key: &str,
            default: u64,
            min: u64,
            max: u64,
        ) -> InputResult<u64> {
            match get(key) {
                None => Ok(default),
                Some(text) => {
                    let value = text
                        .trim()
                        .parse::<u64>()
                        .map_err(|_| InputBindingError::Metadata)?;
                    if (min..=max).contains(&value) {
                        Ok(value)
                    } else {
                        Err(InputBindingError::Metadata)
                    }
                }
            }
        }
        let flag = |key: &str, default: bool| -> InputResult<bool> {
            match get(key).as_deref().map(str::trim) {
                None => Ok(default),
                Some("1") => Ok(true),
                Some("0") => Ok(false),
                Some(_) => Err(InputBindingError::Metadata),
            }
        };
        let inline = flag("LELEKA_PLE_SYNC_SUBMIT", false)?;
        let keepalive_ms = number(&get, "LELEKA_SSD_KEEPALIVE_MS", 100, 0, 10_000)?;
        Ok(Self {
            enabled: flag("LELEKA_PLE_READER", true)?,
            cache_rows: number(&get, "LELEKA_PLE_ROW_CACHE", 1 << 20, 0, PLE_ROWS)?,
            max_inflight: number(&get, "LELEKA_PLE_INFLIGHT", 64, 1, 1024)? as usize,
            inline,
            keepalive: if inline {
                Duration::ZERO
            } else {
                Duration::from_millis(keepalive_ms)
            },
            keepalive_window: Duration::from_secs(number(
                &get,
                "LELEKA_SSD_KEEPALIVE_WINDOW_S",
                60,
                1,
                86_400,
            )?),
            direct: flag("LELEKA_PLE_DIRECT", cfg!(target_os = "linux"))?,
        })
    }

    fn from_environment() -> InputResult<Self> {
        Self::from_values(|key| crate::settings::process().env().get(key))
    }
}

/// Rows in flight (or about to be read synchronously) for one token.
pub(crate) enum PlePending {
    Reader(Ticket, [u64; HEADS]),
    Rows([u64; HEADS]),
}

/// Decode one batch of 16 raw rows exactly as `ple_row` decodes a single one.
pub(super) fn decode_batch(bytes: &[u8]) -> InputResult<Vec<Box<[f32]>>> {
    if bytes.len() != HEADS * ROW_BYTES {
        return Err(InputBindingError::Read);
    }
    bytes
        .chunks_exact(ROW_BYTES)
        .map(|row| decode::row(20, row, PLE_ROW_VALUES))
        .collect()
}

/// An unbuffered duplicate of `file`, accepted only if it names the same inode
/// and size and serves an aligned page read; otherwise `None`.
#[cfg(target_os = "linux")]
fn direct_handle(file: &std::fs::File, table_offset: u64) -> Option<std::fs::File> {
    use leleka_model_format::ple_reader::probe_aligned_read;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let path = format!("/proc/self/fd/{}", file.as_raw_fd());
    let direct = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(rustix::fs::OFlags::DIRECT.bits() as i32)
        .open(path)
        .ok()?;
    let (a, b) = (file.metadata().ok()?, direct.metadata().ok()?);
    if !b.is_file() || (a.dev(), a.ino(), a.len()) != (b.dev(), b.ino(), b.len()) {
        return None;
    }
    probe_aligned_read(&direct, table_offset).then_some(direct)
}

#[cfg(not(target_os = "linux"))]
fn direct_handle(_file: &std::fs::File, _table_offset: u64) -> Option<std::fs::File> {
    None
}

impl ModelBinding {
    /// The lazily opened reader, `None` when disabled or unavailable (then the
    /// synchronous path serves). A busy artifact is retried, not cached.
    fn ple_reader(&self) -> InputResult<Option<&PleReader>> {
        if let Some(reader) = self.ple_reader.get() {
            return Ok(reader.as_ref());
        }
        let policy = PlePolicy::from_environment()?;
        let reader = if policy.enabled {
            self.open_ple_reader(&policy)?
        } else {
            None
        };
        Ok(self.ple_reader.get_or_init(|| reader).as_ref())
    }

    fn open_ple_reader(&self, policy: &PlePolicy) -> InputResult<Option<PleReader>> {
        let source = {
            let artifact = self
                .artifact
                .try_borrow()
                .map_err(|_| InputBindingError::Busy)?;
            artifact.row_table_source(TensorRole::Global(GlobalRole::PerLayerTokenEmbedding))
        };
        let source = match source {
            Ok(source) if source.n_rows == PLE_ROWS && source.row_bytes == ROW_BYTES as u64 => {
                source
            }
            _ => {
                eprintln!(
                    "leleka-ple-reader-unavailable: row table geometry; using synchronous reads"
                );
                return Ok(None);
            }
        };
        let mut config = PleReaderConfig::new(source.table_offset, source.n_rows);
        config.row_bytes = ROW_BYTES;
        config.max_inflight = policy.max_inflight;
        config.cache_rows = policy.cache_rows;
        config.io_threads = if policy.inline { Some(0) } else { None };
        config.expected_len = Some(source.file_size);
        let direct = if policy.direct {
            direct_handle(&source.file, source.table_offset)
        } else {
            None
        };
        let file = direct.unwrap_or(source.file);
        let mut reader = match PleReader::open(std::sync::Arc::new(file), config) {
            Ok(reader) => reader,
            Err(error) => {
                eprintln!("leleka-ple-reader-unavailable: {error}; using synchronous reads");
                return Ok(None);
            }
        };
        reader.set_keepalive(policy.keepalive, policy.keepalive_window);
        Ok(Some(reader))
    }

    /// Start fetching the 16 rows of a token; bounds are checked first.
    pub(crate) fn ple_issue(&self, rows: &[u64; HEADS]) -> InputResult<PlePending> {
        if rows.iter().any(|&row| row >= PLE_ROWS) {
            return Err(InputBindingError::Range);
        }
        match self.ple_reader()? {
            Some(reader) => {
                let indices: [u32; HEADS] = rows.map(|row| row as u32);
                Ok(PlePending::Reader(reader.issue(&indices), *rows))
            }
            None => Ok(PlePending::Rows(*rows)),
        }
    }

    /// The decoded rows, in request order.
    pub(crate) fn ple_collect(&self, pending: PlePending) -> InputResult<Vec<Box<[f32]>>> {
        match pending {
            PlePending::Reader(ticket, _) => {
                let reader = self.ple_reader()?.ok_or(InputBindingError::Read)?;
                let bytes = reader
                    .collect(ticket)
                    .map_err(|_| InputBindingError::Read)?;
                decode_batch(&bytes)
            }
            PlePending::Rows(rows) => rows.iter().map(|&row| self.ple_row(row)).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn policy(pairs: &[(&str, &str)]) -> InputResult<PlePolicy> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        PlePolicy::from_values(|key| map.get(key).cloned())
    }

    #[test]
    fn defaults_match_the_original_engine() {
        let p = policy(&[]).unwrap();
        assert!(p.enabled);
        assert_eq!((p.cache_rows, p.max_inflight), (1 << 20, 64));
        assert_eq!(
            (p.keepalive, p.keepalive_window),
            (Duration::from_millis(100), Duration::from_secs(60))
        );
        assert!(!p.inline);
    }

    #[test]
    fn sync_submit_turns_keepalive_off() {
        assert_eq!(
            policy(&[("LELEKA_PLE_SYNC_SUBMIT", "1")])
                .unwrap()
                .keepalive,
            Duration::ZERO
        );
    }

    #[test]
    fn invalid_values_are_refused_not_defaulted() {
        for (k, v) in [
            ("LELEKA_PLE_INFLIGHT", "0"),
            ("LELEKA_PLE_INFLIGHT", "1025"),
            ("LELEKA_PLE_INFLIGHT", "x"),
            ("LELEKA_PLE_ROW_CACHE", "-1"),
            ("LELEKA_PLE_ROW_CACHE", "320001537"),
            ("LELEKA_SSD_KEEPALIVE_MS", "10001"),
            ("LELEKA_SSD_KEEPALIVE_WINDOW_S", "0"),
            ("LELEKA_PLE_READER", "yes"),
            ("LELEKA_PLE_DIRECT", "2"),
        ] {
            assert_eq!(
                policy(&[(k, v)]),
                Err(InputBindingError::Metadata),
                "{k}={v}"
            );
        }
        assert!(
            policy(&[("LELEKA_PLE_ROW_CACHE", "0"), ("LELEKA_PLE_READER", "0")])
                .unwrap()
                .cache_rows
                == 0
        );
    }

    #[test]
    fn decode_batch_equals_single_row_decoding_and_checks_length() {
        let mut bytes = Vec::new();
        for r in 0..HEADS {
            for k in 0..ROW_BYTES {
                bytes.push(if k % 18 < 2 {
                    [0x00, 0x3C][k % 18]
                } else {
                    (r * 5 + k) as u8
                }); // f16 1.0 scale per 18-byte block
            }
        }
        let batch = decode_batch(&bytes).unwrap();
        for (r, row) in batch.iter().enumerate() {
            let single = decode::row(
                20,
                &bytes[r * ROW_BYTES..(r + 1) * ROW_BYTES],
                PLE_ROW_VALUES,
            )
            .unwrap();
            assert_eq!(row, &single);
        }
        assert_eq!(
            decode_batch(&bytes[1..]).unwrap_err(),
            InputBindingError::Read
        );
    }
}
