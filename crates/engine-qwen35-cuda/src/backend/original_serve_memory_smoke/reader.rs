//! The reader scenario: decode speed and the memfd's residency while a competing reader streams a big file
//! through the page cache (what the Original did when it read the KAR file next to the memfd): phase A without the
//! reader, B with it, C after.
use super::{Mem, NO_STOP, PathBuf, number, print_report, text};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The knobs of the reader run.
struct Reader {
    path: PathBuf,
    gib: u64,
    n: usize,
    new_tokens: usize,
}
impl Reader {
    fn from_env() -> Reader {
        let path = PathBuf::from(text("LELEKA_MEM_READER_FILE", ""));
        assert!(path.is_file(), "LELEKA_MEM_READER_FILE must name a big file");
        let gib = number("LELEKA_MEM_READER_GIB", 40) as u64;
        let n = number("LELEKA_MEM_READER_REQS", 6);
        let new_tokens = number("LELEKA_MEM_READER_NEW", 96);
        Reader { path, gib, n, new_tokens }
    }
}
/// Streams the file through the page cache until `gib` GiB were read, the file ends or `stop` is set.
fn spawn_reader(
    path: PathBuf,
    gib: u64,
    stop: Arc<AtomicBool>,
    read_bytes: Arc<AtomicU64>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        use std::io::Read;
        let mut file = std::fs::File::open(path).expect("reader file");
        let mut buf = vec![0u8; 16 << 20];
        while !stop.load(Ordering::Relaxed) && read_bytes.load(Ordering::Relaxed) < gib << 30 {
            match file.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(k) => {
                    read_bytes.fetch_add(k as u64, Ordering::Relaxed);
                }
            }
        }
    })
}
fn print_means(a: &[f64], b: &[f64], c: &[f64]) {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    eprintln!(
        "MEM-READER decode tok/s mean: A {:.2} B {:.2} C {:.2} (B/A {:.3})",
        mean(a),
        mean(b),
        mean(c),
        mean(b) / mean(a).max(1e-9)
    );
}
/// One measured phase of the reader scenario: its label and the prompt each of its requests extends.
#[derive(Clone, Copy)]
struct ReaderPhase<'a> {
    label: &'a str,
    prompt: &'a [u32],
}
impl Mem<'_, '_> {
    pub(super) fn reader(&mut self) {
        let cfg = Reader::from_env();
        let prompt = self.prompt("<|im_start|>user\nExplain.\n", 1, 3000);
        NO_STOP.store(true, Ordering::Relaxed);
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        self.reader_phase(ReaderPhase { label: "A-no-reader", prompt: &prompt }, &cfg, &mut a, &|| true);
        let stop = Arc::new(AtomicBool::new(false));
        let read_bytes = Arc::new(AtomicU64::new(0));
        let reader = spawn_reader(cfg.path.clone(), cfg.gib, stop.clone(), read_bytes.clone());
        // B lasts until the reader has streamed its volume (or finished): a request every ~1-2 s, minutes of
        // page-cache churn
        let (rb, st, gib) = (read_bytes.clone(), stop.clone(), cfg.gib);
        let phase = ReaderPhase { label: "B-reader", prompt: &prompt };
        self.reader_phase(phase, &cfg, &mut b, &move || {
            rb.load(Ordering::Relaxed) >= gib << 30 || st.load(Ordering::Relaxed)
        });
        stop.store(true, Ordering::Relaxed);
        reader.join().expect("reader thread");
        eprintln!(
            "MEM-READER the reader streamed {} GiB through the page cache",
            read_bytes.load(Ordering::Relaxed) >> 30
        );
        self.reader_phase(ReaderPhase { label: "C-after", prompt: &prompt }, &cfg, &mut c, &|| true);
        NO_STOP.store(false, Ordering::Relaxed);
        print_means(&a, &b, &c);
        print_report(&self.memory, "reader-end");
    }
    fn swap_counters(&self) -> (u64, u64) {
        let f = self.governor.probe();
        (f.pswpin.unwrap_or(0), f.pswpout.unwrap_or(0))
    }
    fn reader_phase(&mut self, phase: ReaderPhase<'_>, cfg: &Reader, rates: &mut Vec<f64>, until: &dyn Fn() -> bool) {
        for i in 0..usize::MAX {
            if i >= cfg.n && until() {
                break;
            }
            if i >= 4 * cfg.n + 400 {
                break;
            }
            self.reader_request(phase, i, cfg.new_tokens, rates);
        }
    }
    fn reader_request(&mut self, phase: ReaderPhase<'_>, i: usize, new_tokens: usize, rates: &mut Vec<f64>) {
        let ReaderPhase { label, prompt } = phase;
        let (in0, out0) = self.swap_counters();
        let mut p = prompt.to_vec();
        p.extend(self.tok(&format!("<|im_start|>user\nvariant {label} {i}\n")));
        let r = self.serve(&p, new_tokens, None, None);
        let swapped = self.governor.residency_tick();
        let (in1, out1) = self.swap_counters();
        self.guard("reader");
        match r {
            Ok((out, prompt_ms, decode_ms, _)) => {
                let rate = if decode_ms > 0.0 { out.len() as f64 * 1e3 / decode_ms } else { 0.0 };
                rates.push(rate);
                eprintln!(
                    "MEM-READER phase={label} i={i} prompt_ms={prompt_ms:.0} decode_ms={decode_ms:.0} new={} \
                     decode_tok_s={rate:.2} memfd_swapped_mib={} pswpin+={} pswpout+={} avail_mib={}",
                    out.len(),
                    swapped >> 20,
                    in1 - in0,
                    out1 - out0,
                    crate::conversation::memory::available_memory(&self.memory).unwrap_or(0) >> 20
                );
            }
            Err(e) => self.failed.push(format!("reader {label} {i}: {e:?}")),
        }
    }
}
