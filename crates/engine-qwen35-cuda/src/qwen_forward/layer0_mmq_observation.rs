//! Private bounded same-source diagnostic only. No tolerance or quality admission.
use super::contract::{Error, Result};
use std::cell::RefCell;
use std::io::Write;
use std::path::Path;
const ROWS: usize = 4;
const N: usize = 2560;
const SLOTS: usize = 10;
const RAW_WORDS: usize = 256080; // 1,024,320 bytes, below one MiB.
#[derive(Default)]
struct Arm {
    packed: Vec<u32>,
    shared: Vec<u32>,
    final_values: Vec<u32>,
}
#[derive(Default)]
pub(crate) struct Report {
    input: Vec<u32>,
    ids: Vec<u32>,
    weights: Vec<u32>,
    arms: [Arm; 2],
    pub(crate) cache: [[u64; 5]; 3],
    pub(crate) witness: [u64; 3],
}
struct Capture {
    report: Report,
    arm: Option<usize>,
    row: Option<usize>,
    complete: bool,
}
thread_local! { static ACTIVE: RefCell<Option<Capture>> = const { RefCell::new(None) }; }
pub(crate) struct Scope;
impl Scope {
    pub(crate) fn begin() -> Result<Self> {
        ACTIVE.with(|cell| {
            let mut state = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            if state.is_some() {
                return Err(Error::IdentityMismatch);
            }
            let mut report = Report::default();
            reserve(&mut report.input, ROWS * N)?;
            reserve(&mut report.ids, ROWS * SLOTS)?;
            reserve(&mut report.weights, ROWS * SLOTS)?;
            for arm in &mut report.arms {
                reserve(&mut arm.packed, ROWS * SLOTS * N)?;
                reserve(&mut arm.shared, ROWS * N)?;
                reserve(&mut arm.final_values, ROWS * N)?;
            }
            *state = Some(Capture { report, arm: None, row: None, complete: false });
            Ok(Self)
        })
    }
    pub(crate) fn take(&self) -> Result<Report> {
        ACTIVE.with(|cell| {
            let mut state = cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?;
            let capture = state.as_ref().ok_or(Error::IdentityMismatch)?;
            if !capture.complete || capture.arm.is_some() || capture.row.is_some() {
                return Err(Error::IdentityMismatch);
            }
            state.take().map(|c| c.report).ok_or(Error::IdentityMismatch)
        })
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.with(|c| {
            *c.borrow_mut() = None;
        });
    }
}
fn reserve(values: &mut Vec<u32>, len: usize) -> Result<()> {
    values.try_reserve_exact(len).map_err(|_| Error::InputAllocation)
}
fn with_capture<T>(f: impl FnOnce(&mut Capture) -> Result<T>) -> Result<T> {
    ACTIVE.with(|cell| {
        f(cell.try_borrow_mut().map_err(|_| Error::IdentityMismatch)?.as_mut().ok_or(Error::IdentityMismatch)?)
    })
}
pub(crate) fn enabled() -> bool {
    ACTIVE.with(|c| c.borrow().is_some())
}
pub(crate) fn input(index: usize, values: &[f32], ids: &[u32], weights: &[f32]) -> Result<()> {
    with_capture(|c| {
        if index >= ROWS
            || values.len() != N
            || ids.len() != SLOTS
            || weights.len() != SLOTS
            || c.report.input.len() != index * N
            || c.arm.is_some()
        {
            return Err(Error::IdentityMismatch);
        }
        if values.iter().chain(weights).any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        c.report.input.extend(values.iter().map(|v| v.to_bits()));
        c.report.ids.extend_from_slice(ids);
        c.report.weights.extend(weights.iter().map(|v| v.to_bits()));
        Ok(())
    })
}
pub(crate) fn validate_input(index: usize, values: &[f32], ids: &[u32], weights: &[f32]) -> Result<()> {
    with_capture(|c| {
        if index >= ROWS
            || values.len() != N
            || ids.len() != SLOTS
            || weights.len() != SLOTS
            || c.report.input.len() != ROWS * N
        {
            return Err(Error::IdentityMismatch);
        }
        if !values.iter().map(|v| v.to_bits()).eq(c.report.input[index * N..(index + 1) * N].iter().copied())
            || ids != &c.report.ids[index * SLOTS..(index + 1) * SLOTS]
            || !weights
                .iter()
                .map(|v| v.to_bits())
                .eq(c.report.weights[index * SLOTS..(index + 1) * SLOTS].iter().copied())
        {
            return Err(Error::IdentityMismatch);
        }
        Ok(())
    })
}
pub(crate) fn cache(index: usize, counters: [u64; 5]) -> Result<()> {
    with_capture(|c| {
        if index > 2 {
            return Err(Error::IdentityMismatch);
        }
        c.report.cache[index] = counters;
        Ok(())
    })
}
pub(crate) struct ArmScope;
pub(crate) fn arm(index: usize) -> Result<ArmScope> {
    with_capture(|c| {
        if index > 1 || c.arm.is_some() || c.row.is_some() || c.report.input.len() != ROWS * N {
            return Err(Error::IdentityMismatch);
        }
        c.arm = Some(index);
        Ok(ArmScope)
    })
}
impl Drop for ArmScope {
    fn drop(&mut self) {
        ACTIVE.with(|s| {
            if let Some(c) = s.borrow_mut().as_mut() {
                c.arm = None;
                c.row = None;
            }
        });
    }
}
pub(crate) fn row(position: u64) -> Result<()> {
    with_capture(|c| {
        let i = usize::try_from(position).map_err(|_| Error::InvalidPosition)?;
        let a = c.arm.ok_or(Error::IdentityMismatch)?;
        if i >= ROWS || c.report.arms[a].packed.len() != i * SLOTS * N || c.report.arms[a].shared.len() != i * N {
            return Err(Error::IdentityMismatch);
        }
        c.row = Some(i);
        Ok(())
    })
}
pub(crate) fn packed_shared(packed: &[f32], shared: &[f32]) -> Result<()> {
    with_capture(|c| {
        let row = c.row.ok_or(Error::IdentityMismatch)?;
        let a = c.arm.ok_or(Error::IdentityMismatch)?;
        let arm = &mut c.report.arms[a];
        if packed.len() != SLOTS * N
            || shared.len() != N
            || arm.packed.len() != row * SLOTS * N
            || arm.shared.len() != row * N
        {
            return Err(Error::IdentityMismatch);
        }
        if packed.iter().chain(shared).any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        arm.packed.extend(packed.iter().map(|v| v.to_bits()));
        arm.shared.extend(shared.iter().map(|v| v.to_bits()));
        Ok(())
    })
}
pub(crate) fn final_values(index: usize, values: &[f32]) -> Result<()> {
    with_capture(|c| {
        let a = c.arm.ok_or(Error::IdentityMismatch)?;
        let arm = &mut c.report.arms[a];
        if index >= ROWS
            || values.len() != N
            || arm.final_values.len() != index * N
            || values.iter().any(|v| !v.is_finite())
        {
            return Err(Error::IdentityMismatch);
        }
        arm.final_values.extend(values.iter().map(|v| v.to_bits()));
        Ok(())
    })
}
pub(crate) fn complete(witness: [u64; 3]) -> Result<()> {
    with_capture(|c| {
        if c.arm.is_some()
            || c.row.is_some()
            || c.report.input.len() != ROWS * N
            || c.report.ids.len() != ROWS * SLOTS
            || c.report.weights.len() != ROWS * SLOTS
            || c.report.arms.iter().any(|a| {
                a.packed.len() != ROWS * SLOTS * N || a.shared.len() != ROWS * N || a.final_values.len() != ROWS * N
            })
        {
            return Err(Error::IdentityMismatch);
        }
        if witness != [1, 40, 0] {
            return Err(Error::IdentityMismatch);
        }
        c.report.witness = witness;
        c.complete = true;
        Ok(())
    })
}
/// Which tensor of the layer-0 capture a comparison line describes: its role, input row, route slot and expert.
struct ComparedTensor {
    role: &'static str,
    row: usize,
    slot: Option<usize>,
    expert: Option<u32>,
}
fn comparison(tensor: ComparedTensor, a: &[u32], b: &[u32]) -> String {
    let ComparedTensor { role, row, slot, expert } = tensor;
    assert_eq!(a.len(), b.len());
    let first = a.iter().zip(b).position(|(a, b)| a != b);
    let count = a.iter().zip(b).filter(|(a, b)| a != b).count();
    let max = a
        .iter()
        .zip(b)
        .map(|(a, b)| (f64::from(f32::from_bits(*a)) - f64::from(f32::from_bits(*b))).abs())
        .fold(0.0, f64::max);
    format!("{role}\t{row}\t{slot:?}\t{expert:?}\t{}\t{count}\t{first:?}\t{max}\n", a.len())
}
impl Report {
    pub(crate) fn write_after_cleanup(&self, root: &Path) -> std::io::Result<()> {
        if !root.is_absolute() {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new().mode(0o700).create(root)?;
        }
        #[cfg(not(unix))]
        std::fs::DirBuilder::new().create(root)?;
        let (manifest, total) = self.write_raw_files(root)?;
        assert_eq!(total, RAW_WORDS);
        let comparisons = self.comparisons();
        let complete = format!(
            "layer=0 rows=4 same_input=true same_routes=true same_origin=true native_first=true \
             resident_witness={:?} cache_counters={:?} raw_words={} allocated_bytes=0 txn_aborted=true \
             injected=false published=false mtp=false head=false quality_pass=false speed_claim=false\n",
            self.witness, self.cache, total
        );
        for (name, text) in [("MANIFEST.tsv", manifest), ("COMPARISON.tsv", comparisons), ("COMPLETE.txt", complete)] {
            let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(root.join(name))?;
            f.write_all(text.as_bytes())?;
            f.sync_all()?;
        }
        Ok(())
    }
    // Every raw word file with its digest line; returns the manifest and the total word count.
    fn write_raw_files(&self, root: &Path) -> std::io::Result<(String, usize)> {
        let mut total = 0;
        let mut manifest = String::from("file\twords\tsha256\n");
        for (name, words) in [
            ("input.f32", &self.input),
            ("route_ids.i32", &self.ids),
            ("route_weights.f32", &self.weights),
            ("native.packed_down.f32", &self.arms[0].packed),
            ("native.shared_scaled.f32", &self.arms[0].shared),
            ("native.final.f32", &self.arms[0].final_values),
            ("mmq.packed_down.f32", &self.arms[1].packed),
            ("mmq.shared_scaled.f32", &self.arms[1].shared),
            ("mmq.final.f32", &self.arms[1].final_values),
        ] {
            total += words.len();
            let hex = write_raw_file(&root.join(name), words)?;
            manifest.push_str(&format!("{name}\t{}\t{hex}\n", words.len()));
        }
        Ok((manifest, total))
    }
    fn comparisons(&self) -> String {
        let mut comparisons = String::from("role\trow\tslot\texpert\twords\tdifferent\tfirst_word\tmax_abs\n");
        for row in 0..ROWS {
            self.push_row_comparisons(row, &mut comparisons);
        }
        comparisons
    }
    fn push_row_comparisons(&self, row: usize, comparisons: &mut String) {
        for slot in 0..SLOTS {
            let lo = (row * SLOTS + slot) * N;
            let tensor = ComparedTensor {
                role: "packed_down",
                row,
                slot: Some(slot),
                expert: Some(self.ids[row * SLOTS + slot]),
            };
            comparisons.push_str(&comparison(
                tensor,
                &self.arms[0].packed[lo..lo + N],
                &self.arms[1].packed[lo..lo + N],
            ));
        }
        let lo = row * N;
        comparisons.push_str(&comparison(
            ComparedTensor { role: "shared_scaled", row, slot: None, expert: None },
            &self.arms[0].shared[lo..lo + N],
            &self.arms[1].shared[lo..lo + N],
        ));
        comparisons.push_str(&comparison(
            ComparedTensor { role: "final", row, slot: None, expert: None },
            &self.arms[0].final_values[lo..lo + N],
            &self.arms[1].final_values[lo..lo + N],
        ));
    }
}
// One raw word file, created fresh and synced; returns the hex SHA-256 of its bytes.
fn write_raw_file(path: &Path, words: &[u32]) -> std::io::Result<String> {
    use sha2::Digest;
    use std::fmt::Write as _;
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut digest = sha2::Sha256::new();
    for word in words {
        let b = word.to_le_bytes();
        f.write_all(&b)?;
        digest.update(b);
    }
    f.sync_all()?;
    let mut hex = String::new();
    for b in digest.finalize() {
        write!(&mut hex, "{b:02x}").expect("String write");
    }
    Ok(hex)
}
