//! Ignored probes against the real KAR archive and a GPU: dump the decoded PLE rows as FNV hashes for comparison
//! with the Original, and check that the batch read equals the sixteen-row reads. They admit a plain file path
//! through the same verification as production.

use super::{BindingIdentity, KarPleBinding, KarPleCache, PLE_ROWS};
use crate::model_binding::kar_ple_source::pinned_profile;
use leleka_cuda_driver::Driver;
use leleka_model_format::kar::{KarInspection, VerifiedKarPleArtifact};
use std::io::Write;

fn fnv(values: &[f32]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for v in values {
        for b in v.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

// The pinned, verified KAR archive of the probe environment, bound to a test identity.
fn probe_binding(archive: String) -> KarPleBinding {
    let file = std::fs::File::open(archive).expect("archive opens");
    let inspection = KarInspection::inspect(file).expect("inspect");
    let artifact = VerifiedKarPleArtifact::verify(inspection.into_owner_controlled(), pinned_profile().unwrap())
        .expect("pinned verify");
    let identity = BindingIdentity::test_identity();
    KarPleBinding::new(&identity, artifact, std::sync::Arc::new(crate::settings::Settings::from_environment()))
        .expect("binding")
}
// The rows of the rows file padded to whole sixteens, and how many of them were asked for.
fn probe_rows(rows_path: String) -> (Vec<u64>, usize) {
    let mut rows: Vec<u64> = std::fs::read_to_string(rows_path)
        .expect("rows file readable")
        .split_whitespace()
        .map(|t| t.parse().expect("row number"))
        .collect();
    let wanted = rows.len();
    while !rows.len().is_multiple_of(16) {
        rows.push(*rows.last().unwrap());
    }
    (rows, wanted)
}

#[test]
#[ignore = "reads the real 55 GB KAR archive and uses the GPU; set LELEKA_PLE_PROBE_ARCHIVE and LELEKA_PLE_PROBE_ROWS"]
fn dump_decoded_rows_for_original_comparison() {
    let archive = std::env::var("LELEKA_PLE_PROBE_ARCHIVE").expect("archive path");
    let rows_path = std::env::var("LELEKA_PLE_PROBE_ROWS").expect("rows file");
    let (rows, wanted) = probe_rows(rows_path);
    let binding = probe_binding(archive);
    let driver = Driver::load().expect("driver");
    let device = driver.device(0).expect("device0");
    let context = device.create_context(2usize << 30).expect("context");
    let mut cache = KarPleCache::new(&context, &binding).expect("cache");
    let mut dump = std::env::var("LELEKA_PLE_PROBE_DUMP").ok().map(|p| std::fs::File::create(p).expect("dump file"));
    let mut done = 0;
    for chunk in rows.as_chunks::<16>().0.iter() {
        let batch: [u64; 16] = *chunk;
        let values = cache.gather(&binding, &batch).expect("gather");
        for (i, row) in batch.iter().enumerate() {
            if done + i < wanted {
                println!("row={} fnv1a64={:016x}", row, fnv(&values[i * 160..(i + 1) * 160]));
            }
        }
        if let Some(dump) = dump.as_mut() {
            for v in values.iter() {
                dump.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        done += 16;
    }
}

// A deterministic spread over the whole table plus the first and last rows, more than one reader thread's share.
fn spread_rows() -> Vec<u64> {
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut rows: Vec<u64> = (0..40_000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % PLE_ROWS
        })
        .collect();
    rows[0] = 0;
    rows[1] = PLE_ROWS - 1;
    while !rows.len().is_multiple_of(16) {
        rows.push(7);
    }
    rows
}

#[test]
#[ignore = "reads the real 55 GB KAR archive (full payload verification); set LELEKA_PLE_PROBE_ARCHIVE"]
fn batch_read_equals_the_sixteen_row_reads() {
    let archive = std::env::var("LELEKA_PLE_PROBE_ARCHIVE").expect("archive path");
    let binding = probe_binding(archive);
    let rows = spread_rows();
    let batch = binding.read_rows_batch(&rows).expect("batch read");
    assert_eq!(batch.len(), rows.len());
    for (i, chunk) in rows.as_chunks::<16>().0.iter().enumerate() {
        let sixteen = binding.read_rows(chunk.try_into().unwrap()).expect("16-row read");
        for (j, packet) in sixteen.iter().enumerate() {
            assert_eq!(packet.payload(), batch[i * 16 + j].payload(), "row {}", chunk[j]);
            assert_eq!(packet.partition(), batch[i * 16 + j].partition(), "row {}", chunk[j]);
        }
    }
    println!("batch read equals the 16-row reads for {} rows", rows.len());
}
