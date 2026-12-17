//! Pins the pinned-arena plan: FNV recurrence, shared header layout and file admission, pin cap and sliced
//! registration decisions with their notes, and that the parallel load equals a serial read with layer checksums.

use super::*;

fn temp(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("leleka_pinned_{}_{name}", std::process::id()));
    p
}

#[test]
fn fnv_matches_the_textbook_recurrence_with_the_originals_seed() {
    assert_eq!(fnv1a64(b"", FNV_SEED), FNV_SEED);
    // FNV-1a over "a" with the standard offset is 0xaf63dc4c8601ec8c; the Original's seed differs by one digit
    assert_eq!(fnv1a64(b"a", 14_695_981_039_346_656_037), 0xaf63_dc4c_8601_ec8c);
    assert_ne!(fnv1a64(b"a", FNV_SEED), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a64(b"ab", FNV_SEED), fnv1a64(b"b", fnv1a64(b"a", FNV_SEED)), "chaining through the seed");
}

/// A shared-arena header, its encoding and the file size it plans for.
struct SharedHeader {
    h: SharedArenaHeader,
    e: [u8; SHARED_ARENA_HEADER_STRUCT_BYTES],
    size: u64,
}

const SHARED_PATH: &str = "/dev/shm/x";

fn shared_header() -> SharedHeader {
    let h = SharedArenaHeader::new(1 << 20, 0xfeed);
    let e = h.encode();
    let size = SHARED_ARENA_HEADER_BYTES + (1 << 20);
    SharedHeader { h, e, size }
}

fn assert_header_round_trips(s: &SharedHeader) {
    assert_eq!(&s.e[..15], b"LELEKA-ARENA-V1");
    assert_eq!(SharedArenaHeader::decode(&s.e), Some(s.h));
    assert_eq!(SharedArenaHeader::decode(&s.e[..71]), None);
}

fn assert_shared_file_is_created_or_reused(s: &SharedHeader) {
    let (p, size, e, h) = (SHARED_PATH, s.size, &s.e, s.h);
    assert_eq!(plan_shared_file(p, 1 << 20, 0, None).unwrap_err(), "shared arena requires a nonzero pack hash");
    assert_eq!(plan_shared_file(p, u64::MAX, 1, None).unwrap_err(), "shared arena size overflows its header");
    assert_eq!(
        plan_shared_file(p, 1 << 20, 0xfeed, None),
        Ok(SharedFileAction::Create { file_bytes: size, header: h })
    );
    assert_eq!(
        plan_shared_file(p, 1 << 20, 0xfeed, Some((0, &[]))),
        Ok(SharedFileAction::Create { file_bytes: size, header: h })
    );
    assert_eq!(plan_shared_file(p, 1 << 20, 0xfeed, Some((size, e))), Ok(SharedFileAction::Reuse { file_bytes: size }));
}

fn assert_mismatched_shared_files_are_refused(s: &SharedHeader) {
    let (p, size, e) = (SHARED_PATH, s.size, &s.e);
    assert_eq!(
        plan_shared_file(p, 1 << 20, 0xfeed, Some((size + 1, e))).unwrap_err(),
        format!("shared arena {p} is {} B, expected {size} B including its header", size + 1)
    );
    assert_eq!(
        plan_shared_file(p, 1 << 20, 0xbeef, Some((size, e))).unwrap_err(),
        format!("shared arena {p} was written for pack hash 000000000000feed, expected 000000000000beef")
    );
    let mut bad = *e;
    bad[3] ^= 1;
    assert_eq!(
        plan_shared_file(p, 1 << 20, 0xfeed, Some((size, &bad))).unwrap_err(),
        format!("shared arena {p} has an incompatible or missing header")
    );
    assert!(
        plan_shared_file(p, 1 << 21, 0xfeed, Some((SHARED_ARENA_HEADER_BYTES + (1 << 21), e)))
            .unwrap_err()
            .contains("incompatible"),
        "arena_bytes mismatch"
    );
    assert!(plan_shared_file(p, 1 << 20, 0xfeed, Some((size, &e[..10]))).unwrap_err().contains("incompatible"));
}

#[test]
fn header_layout_and_admission() {
    let s = shared_header();
    assert_header_round_trips(&s);
    assert_shared_file_is_created_or_reused(&s);
    assert_mismatched_shared_files_are_refused(&s);
    assert_eq!(shared_mapping_note("/dev/shm/a"), "MAP_SHARED file /dev/shm/a (pack hash checked)");
}

#[cfg(unix)]
#[test]
fn the_shared_file_is_created_once_then_checked() {
    let path = temp("shared");
    let _ = std::fs::remove_file(&path);
    let (_f, action) = open_shared_arena_file(&path, 8192, 0xabc).unwrap();
    assert!(matches!(action, SharedFileAction::Create { file_bytes, .. } if file_bytes == 4096 + 8192));
    assert_eq!(std::fs::metadata(&path).unwrap().len(), 4096 + 8192);
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    let (_f, again) = open_shared_arena_file(&path, 8192, 0xabc).unwrap();
    assert_eq!(again, SharedFileAction::Reuse { file_bytes: 4096 + 8192 });
    assert!(open_shared_arena_file(&path, 8192, 0xabd).unwrap_err().contains("was written for pack hash"));
    assert!(open_shared_arena_file(&path, 4096, 0xabc).unwrap_err().contains("expected"));
    assert_eq!(open_shared_arena_file(&path, 8192, 0).unwrap_err(), "shared arena requires a nonzero pack hash");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn pin_cap_environment_and_bounds() {
    assert_eq!(arena_pin_cap_gib(None), -1);
    assert_eq!(arena_pin_cap_gib(Some("")), -1);
    assert_eq!(arena_pin_cap_gib(Some("auto")), -2);
    assert_eq!(arena_pin_cap_gib(Some("0")), 0);
    assert_eq!(arena_pin_cap_gib(Some("24")), 24);
    assert_eq!(arena_pin_cap_gib(Some("-3")), -1);
    assert_eq!(arena_pin_cap_gib(Some("12abc")), 12);
    assert_eq!(arena_pin_cap_gib(Some("abc")), 0);
    assert_eq!(uniform_bounds(10, 4), vec![0, 4, 8]);
    assert_eq!(uniform_bounds(12, 4), vec![0, 4, 8, 12]);
    assert!(uniform_bounds(3, 4).is_empty());
    assert!(uniform_bounds(10, 0).is_empty());
    assert!(arena_lock_enabled(None) && arena_lock_enabled(Some("1")) && !arena_lock_enabled(Some("0")));
}

fn assert_pin_decisions_and_caps() {
    let gib = 1u64 << 30;
    let d = decide_pin(64 * gib, 10, 0, -1);
    assert_eq!((d.cap, d.capped), (0, false));
    let d = decide_pin(64 * gib, 10, 0, 24);
    assert_eq!((d.cap, d.cap_why, d.capped), (24 * gib, "by LELEKA_ARENA_PIN_GIB", true));
    // the engine's cap wins over the environment; a cap above the arena is not a cap; one slice cannot be sliced
    assert_eq!(decide_pin(64 * gib, 10, 8 * gib, 24).cap, 8 * gib);
    assert!(!decide_pin(16 * gib, 10, 24 * gib, -1).capped);
    assert!(!decide_pin(64 * gib, 1, 8 * gib, -1).capped);
}

fn assert_slices_stop_at_the_refusal_and_the_limit() {
    let bounds = uniform_bounds(100, 10);
    let refuse_at = 40;
    let r = pin_sliced(&bounds, None, |off, _| off < refuse_at);
    assert_eq!(r, SlicedPin { slice_starts: vec![0, 10, 20, 30], registered_bytes: 40, registered_slices: 4 });
    let r = pin_sliced(&bounds, Some(55), |_, _| true);
    assert_eq!((r.registered_slices, r.registered_bytes), (5, 50));
    let r = pin_sliced(&bounds, Some(55), |_, _| true);
    assert_eq!(r.slice_starts.last(), Some(&40), "slice 50..60 would pass the limit");
}

const GPU_BUDGET: &str = "the GPU's shared-memory budget";

fn assert_the_constructors_note() {
    let gib = 1u64 << 30;
    let capped = decide_pin(64 * gib, 10, 0, 24);
    let pinned = SlicedPin { slice_starts: vec![0], registered_bytes: 24 * gib, registered_slices: 24 };
    assert_eq!(
        sliced_note(&capped, "", SliceLimit { is_limited: false, limit: 0, why: "" }, &pinned, "MAP_PRIVATE"),
        "cudaHostRegister limited to 24 GiB by LELEKA_ARENA_PIN_GIB; 24 slices pinned (24 GiB); MAP_PRIVATE"
    );
    let refused = decide_pin(64 * gib, 10, 0, -1);
    assert_eq!(
        sliced_note(
            &refused,
            "out of memory",
            SliceLimit { is_limited: true, limit: 26 * gib, why: GPU_BUDGET },
            &pinned,
            "n"
        ),
        "cudaHostRegister of the whole arena FAILED (out of memory); slices capped at 26.0 GiB (the GPU's \
         shared-memory budget; LELEKA_ARENA_PIN_GIB=auto; N sets a cap; #243); 24 slices pinned (24 GiB); n"
    );
}

#[test]
fn pin_decision_and_sliced_registration() {
    assert_pin_decisions_and_caps();
    // slices stop at the driver's refusal and at the limit
    assert_slices_stop_at_the_refusal_and_the_limit();
    // the constructor's note
    assert_the_constructors_note();
}

#[cfg(unix)]
const LAYER_OFFSETS: [u64; 5] = [0, 7_001, 30_000, 31_000, 90_000];
#[cfg(unix)]
const LAYER_LENGTHS: [u64; 5] = [7_000, 22_999, 1_000, 40_000, 9_999];

/// 100 000 random-ish bytes written to `path`.
#[cfg(unix)]
fn write_random_file(path: &std::path::Path) -> Vec<u8> {
    let mut x = 0x1234_5678_9abc_def0u64;
    let file: Vec<u8> = (0..100_000)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 56) as u8
        })
        .collect();
    std::fs::write(path, &file).unwrap();
    file
}

#[cfg(unix)]
fn assert_layers_match_a_serial_read(path: &std::path::Path, file: &[u8], threads: usize, chunk: u64) {
    let (off, len) = (LAYER_OFFSETS, LAYER_LENGTHS);
    let mut dst = vec![0xeeu8; 100_000];
    let stats = load_experts_ranges(path, &mut dst, &off, &len, ReadPlan { threads, chunk_bytes: chunk });
    assert!(stats.ok, "{}", stats.error);
    assert_eq!(stats.layers, 5);
    assert_eq!(stats.bytes, len.iter().sum::<u64>());
    for l in 0..5 {
        let r = off[l] as usize..(off[l] + len[l]) as usize;
        assert_eq!(&dst[r.clone()], &file[r.clone()], "layer {l}");
        assert_eq!(
            stats.layer_checksums[l],
            fnv1a64(&file[r], FNV_SEED),
            "layer {l} checksum (chunking must not change it)"
        );
    }
    assert!(dst[7_000..7_001].iter().all(|b| *b == 0xee), "bytes between layers stay untouched");
}

#[cfg(unix)]
fn assert_uniform_wrapper_reads_the_prefix(path: &std::path::Path, file: &[u8]) {
    let mut dst = vec![0u8; 50_000];
    let stats = load_experts(
        path,
        &mut dst,
        ExpertLayout { blob_bytes: 1000, blobs_per_layer: 10, layers: 5 },
        ReadPlan { threads: 4, chunk_bytes: 3000 },
    );
    assert!(stats.ok);
    assert_eq!(&dst[..], &file[..50_000]);
}

#[cfg(unix)]
fn assert_short_read_names_the_layer_and_offset(path: &std::path::Path) {
    let mut dst = vec![0u8; 200_000];
    let stats =
        load_experts_ranges(path, &mut dst, &[0, 150_000], &[1000, 1000], ReadPlan { threads: 2, chunk_bytes: 512 });
    assert!(!stats.ok && stats.seconds < 0.0);
    assert_eq!(stats.error, "short read in layer 1: got 0 of 512 B at offset 150000");
}

#[cfg(unix)]
fn assert_bad_windows_are_refused_before_any_read(path: &std::path::Path) {
    let mut dst = vec![0u8; 1000];
    assert!(!load_experts_ranges(path, &mut dst, &[0, 500], &[600, 100], ReadPlan { threads: 1, chunk_bytes: 64 }).ok);
    assert!(!load_experts_ranges(path, &mut dst, &[900], &[200], ReadPlan { threads: 1, chunk_bytes: 64 }).ok);
    assert!(!load_experts_ranges(&temp("missing"), &mut dst, &[0], &[10], ReadPlan { threads: 1, chunk_bytes: 64 }).ok);
}

#[cfg(unix)]
#[test]
fn parallel_load_matches_a_serial_read_and_reports_the_layer_checksums() {
    let path = temp("experts");
    // 5 layers of different sizes at uneven offsets, a gap between layers, random-ish bytes
    let file = write_random_file(&path);
    for threads in [1usize, 3, 8] {
        for chunk in [1u64, 97, 4096, 1 << 20] {
            assert_layers_match_a_serial_read(&path, &file, threads, chunk);
        }
    }
    // uniform wrapper
    assert_uniform_wrapper_reads_the_prefix(&path, &file);
    // a short read names the layer and the offset; nothing is silently zero filled
    assert_short_read_names_the_layer_and_offset(&path);
    // hardening: overlapping or out-of-range windows are refused before any read
    assert_bad_windows_are_refused_before_any_read(&path);
    std::fs::remove_file(&path).unwrap();
}
