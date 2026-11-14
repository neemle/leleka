//! Opt-in choice of the MTP draft head's token subset: `LELEKA_DRAFT_VOCAB`.
//!
//! The Original drafts over the rows of the main native head listed in `rt/draft_vocab.bin` (int32 token ids, 106,299
//! of the 248,320 rows, English, code and every CJK token). Upstream Strata ships three smaller or different subsets
//! built with the same tool (`engine/strata/tools/draft_vocab.py`) and selects one with `--draft-vocab en|cyrillic|fr`
//! or
//! `--mtp-draft-vocab FILE`. The English subset (`draft_vocab_en.bin`, 40,525 ids) drops 65,774 head rows from the
//! draft: about 110 MiB less VRAM and a shorter draft LM-head GEMV, at the price that a token outside the subset can
//! never be proposed (CJK, most Cyrillic).
//!
//! The draft only proposes; the verifier decides every token. The output therefore does not depend on the subset in
//! principle. In practice a different subset changes which tokens are accepted, so the verifier windows have other
//! shapes, which can change the rounding class of the verified rows: that is why this stays an opt-in with its own
//! identity gate (`docs/experiments/2026-10-30-draft-vocab-en.md`).
//!
//! `LELEKA_DRAFT_VOCAB` values:
//! * unset, empty, `0`, `off`, `default`: `rt/draft_vocab.bin`, exactly as before (nothing is read or logged).
//! * `en`, `cyrillic`, `fr`: `draft_vocab_<name>.bin` in the same RT directory as `draft_vocab.bin`.
//! * anything else: a path to a subset file.
//!
//! A selected file is accepted only when its sha256 is one of the recorded upstream subsets below (for a name, the
//! digest of that name). A different digest, a wrong size or an id the next stage rejects (outside the vocabulary) is
//! refused: the arm fails to load instead of silently running another subset. A file that does not exist falls back to
//! `rt/draft_vocab.bin` with one log line saying so (an A/B harness must treat that line as an invalid arm).

use crate::original_mtp_rt::{DRAFT_VOCAB_MAX_IDS, DraftVocab, RtError, draft_vocab_path};
use sha2::{Digest, Sha256};
use std::{
    ffi::OsStr,
    fs,
    io::{ErrorKind, Read},
    path::{Path, PathBuf},
};

pub(crate) const ENV: &str = "LELEKA_DRAFT_VOCAB";

/// One recorded upstream subset (Strata `data/`, identical at 41cf05a0, v0.2.7.1 and v0.2.8).
pub(crate) struct KnownSubset {
    pub name: &'static str,
    pub file: &'static str,
    pub sha256: &'static str,
    pub ids: usize,
}

pub(crate) const KNOWN: [KnownSubset; 4] = [
    KnownSubset {
        name: "default",
        file: "draft_vocab.bin",
        sha256: "b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91",
        ids: 106_299,
    },
    KnownSubset {
        name: "en",
        file: "draft_vocab_en.bin",
        sha256: "369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25",
        ids: 40_525,
    },
    KnownSubset {
        name: "cyrillic",
        file: "draft_vocab_cyrillic.bin",
        sha256: "25d7fd1670a2e0ec885868d1718d410a3baab03bceeacf0a156cf93ffe4e1ef4",
        ids: 58_963,
    },
    KnownSubset {
        name: "fr",
        file: "draft_vocab_fr.bin",
        sha256: "42b9993629f757c17ad30fc8c242533cb702330f359e85ba729a70d10ef12a81",
        ids: 46_211,
    },
];

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Setting {
    /// `rt/draft_vocab.bin`.
    Default,
    /// An index into [`KNOWN`] (never 0): the file sits beside `draft_vocab.bin`.
    Named(usize),
    Path(PathBuf),
}

impl Setting {
    pub(crate) fn parse(value: Option<&OsStr>) -> Setting {
        let Some(value) = value else {
            return Setting::Default;
        };
        match value.to_str() {
            None => Setting::Path(PathBuf::from(value)),
            Some("" | "0" | "off" | "default") => Setting::Default,
            Some(text) => match KNOWN.iter().position(|k| k.name == text) {
                Some(0) => Setting::Default,
                Some(index) => Setting::Named(index),
                None => Setting::Path(PathBuf::from(text)),
            },
        }
    }
    pub(crate) fn from_environment() -> Setting {
        Setting::parse(crate::settings::var_os(ENV).as_deref())
    }
}

/// What the setting resolved to, after the file was read and checked.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Selection {
    /// Use `rt/draft_vocab.bin` (no setting).
    Default,
    /// The selected file does not exist: use `rt/draft_vocab.bin` and say so.
    Fallback { requested: String },
    /// A checked subset file.
    Verified { label: &'static str, path: PathBuf, sha256: &'static str, bytes: Vec<u8> },
}

pub(crate) fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn refuse(path: &Path, why: &str) -> RtError {
    RtError::DraftVocabSelection(format!("{ENV}: {} {why}", path.display()))
}

/// Reads and checks the file the setting names against the recorded subsets. Pure over the filesystem: no environment,
/// no log.
pub(crate) fn select(directory: &Path, setting: &Setting) -> Result<Selection, RtError> {
    select_in(directory, setting, &KNOWN)
}

/// [`select`] over an explicit table (the unit tests install digests of synthetic files).
pub(crate) fn select_in(directory: &Path, setting: &Setting, table: &[KnownSubset]) -> Result<Selection, RtError> {
    let (path, wanted) = match setting {
        Setting::Default => return Ok(Selection::Default),
        Setting::Named(index) => (directory.join(table[*index].file), Some(*index)),
        Setting::Path(path) => (path.clone(), None),
    };
    let requested = path.display().to_string();
    let Some(bytes) = read_subset_file(&path)? else {
        return Ok(Selection::Fallback { requested });
    };
    let known = identify(&path, &bytes, wanted, table)?;
    Ok(Selection::Verified { label: known.name, path, sha256: known.sha256, bytes })
}

/// The bytes of the selected file, or `None` when it does not exist: a regular file of whole int32 ids, read once.
fn read_subset_file(path: &Path) -> Result<Option<Vec<u8>>, RtError> {
    let Some(length) = subset_file_length(path)? else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(length as usize).map_err(|_| RtError::Host)?;
    let mut file = fs::File::open(path).map_err(|_| refuse(path, "cannot be opened"))?;
    // one bounded read: a file that grew since the lstat is cut at `length + 1` and refused below
    file.by_ref().take(length + 1).read_to_end(&mut bytes).map_err(|_| refuse(path, "cannot be read"))?;
    if bytes.len() as u64 != length {
        return Err(refuse(path, "changed while it was read"));
    }
    Ok(Some(bytes))
}

/// The byte length of the selected file, or `None` when it does not exist: a regular file of whole int32 ids.
fn subset_file_length(path: &Path) -> Result<Option<u64>, RtError> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(error) => {
            return Err(refuse(path, &format!("cannot be inspected ({})", error.kind())));
        }
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(refuse(path, "is not a regular file"));
    }
    let length = metadata.len();
    if length < 4 || length % 4 != 0 {
        return Err(refuse(path, "is not a whole number of int32 ids"));
    }
    if length / 4 > DRAFT_VOCAB_MAX_IDS {
        return Err(RtError::DraftVocabTooLarge);
    }
    Ok(Some(length))
}

/// The recorded subset whose digest the bytes have (the requested one when the setting named a row).
fn identify<'t>(
    path: &Path,
    bytes: &[u8],
    wanted: Option<usize>,
    table: &'t [KnownSubset],
) -> Result<&'t KnownSubset, RtError> {
    let actual = hex(&Sha256::digest(bytes));
    let known = match wanted {
        Some(index) => (table[index].sha256 == actual).then_some(&table[index]),
        None => table.iter().find(|k| k.sha256 == actual),
    };
    let Some(known) = known else {
        return Err(refuse(
            path,
            &format!(
                "has sha256 {actual}, which is {}; refused",
                match wanted {
                    Some(index) => format!("not the recorded {} subset {}", table[index].name, table[index].sha256),
                    None => "none of the recorded subsets (default, en, cyrillic, fr)".to_string(),
                }
            ),
        ));
    };
    if bytes.len() / 4 != known.ids {
        // unreachable with a matching digest; kept so a wrong table row cannot pass silently
        return Err(refuse(path, "does not hold the recorded number of ids"));
    }
    Ok(known)
}

pub(crate) fn ids_of(bytes: &[u8]) -> Vec<i32> {
    bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect()
}

/// The subset the draft head binds, or `None` to take the default file's own reading.
pub(crate) fn subset(selection: &Selection) -> Option<DraftVocab> {
    match selection {
        Selection::Verified { bytes, .. } => Some(DraftVocab::Subset(ids_of(bytes))),
        Selection::Default | Selection::Fallback { .. } => None,
    }
}

/// `bind_bytes` probe of the selected file: its size (the default file's size when nothing is selected).
pub(crate) fn probe_bytes(directory: &Path, selection: &Selection) -> Option<u64> {
    match selection {
        Selection::Verified { bytes, .. } => Some(bytes.len() as u64),
        Selection::Default | Selection::Fallback { .. } => {
            let path = draft_vocab_path(directory);
            let link = fs::symlink_metadata(&path).ok()?;
            (link.is_file() && !link.file_type().is_symlink()).then_some(link.len())
        }
    }
}

/// The one log line of a non-default setting; `None` for the default.
pub(crate) fn describe(selection: &Selection) -> Option<String> {
    match selection {
        Selection::Default => None,
        Selection::Fallback { requested } => {
            Some(format!("leleka-serve draft-vocab: {ENV} file {requested} not found, FALLBACK to rt/draft_vocab.bin"))
        }
        Selection::Verified { label, path, sha256, bytes } => Some(format!(
            "leleka-serve draft-vocab: {ENV} subset={label} ids={} sha256={sha256} file={}",
            bytes.len() / 4,
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests;
