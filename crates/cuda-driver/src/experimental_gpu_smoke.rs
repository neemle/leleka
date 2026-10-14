//! Root-only GPU smokes for the EXPERIMENTAL closed programs. Compiled only on Linux x86_64 with
//! `cuda-driver`; ignored by default because they need the compiled PTX, frozen pins and an RTX-class device.
//! Each compares the device with the CPU reference of `leleka-experimental-ref` (which is itself checked
//! bit-for-bit against the Original's host code and an emulation of the literal `.cu` text).
//!
//! Run (after TODO-ROOT: build the six PTX files and freeze `experimental::PINS`):
//!   cargo test -p leleka-cuda-driver --features cuda-driver -- --ignored experimental_gpu
use super::experimental::{KvShape, Mode, OptIn, Program};
use super::experimental_gpu::{Experimental, Paged, StreamMap};
use super::{Context, DeviceBuffer, Driver};
use leleka_experimental_ref::{
    cache::{PoolSet, append_cell, gather_q4},
    fwht::fwht256,
    keyless,
    kv_stream::{CTL_INTS, StreamMap as CpuMap},
    layout::{KvFormat, QsaShapes, StreamFormat, stream_runs},
    q4_0::Contraction,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 8) as i32 - (1 << 23)) as f32 * (1.0 / 8_388_608.0)
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn upload<'c>(ctx: &'c Context<'c>, bytes: &[u8]) -> DeviceBuffer<'c> {
    let mut b = ctx.allocate(bytes.len().max(16)).unwrap();
    if bytes.len() >= 16 {
        b.copy_from(bytes).unwrap();
    } else {
        let mut padded = bytes.to_vec();
        padded.resize(16, 0);
        b.copy_from(&padded).unwrap();
    }
    b
}
fn zeroed<'c>(ctx: &'c Context<'c>, bytes: usize) -> DeviceBuffer<'c> {
    upload(ctx, &vec![0u8; bytes.max(16)])
}
fn download(b: &DeviceBuffer<'_>, len: usize) -> Vec<u8> {
    let mut all = vec![0u8; b.len()];
    b.copy_to(&mut all).unwrap();
    all.truncate(len);
    all
}

fn open<'c>(ctx: &'c Context<'c>, program: Program, mode: Mode) -> Experimental<'c> {
    Experimental::open(ctx, program, &OptIn::default().with(mode)).unwrap_or_else(|error| {
        panic!(
            "{} open failed ({error}); TODO-ROOT: build PTX and freeze the pin",
            program.name()
        )
    })
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_fwht256_matches_cpu() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::KvQ4, Mode::KvQ40);
        let mut rng = Rng(0x57a7_0001);
        let rows = 7usize;
        let src: Vec<f32> = (0..rows * 256).map(|_| rng.unit()).collect();
        let (src_b, mut dst_b) = (upload(&ctx, &f32_bytes(&src)), zeroed(&ctx, rows * 1024));
        gpu.fwht256(&src_b, &mut dst_b, rows as u64).unwrap();
        let got = download(&dst_b, rows * 1024);
        let mut worst = 0f32;
        for r in 0..rows {
            let mut want = [0f32; 256];
            fwht256(src[r * 256..(r + 1) * 256].try_into().unwrap(), &mut want);
            for (i, w) in want.iter().enumerate() {
                let g = f32::from_le_bytes(got[(r * 256 + i) * 4..][..4].try_into().unwrap());
                worst = worst.max((g - w).abs());
            }
        }
        assert!(worst <= 1e-6, "worst abs error {worst}");
        println!("EXPERIMENTAL fwht256 rows={rows} worst_abs_error={worst}");
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_q4_append_and_gather_match_cpu() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::KvQ4, Mode::KvQ40);
        let q = QsaShapes::real();
        let p = Paged {
            shape: KvShape::real(),
            pages: 4,
            table_entries: 4,
        };
        let table: Vec<i32> = vec![0, 1, 2, 3];
        let mut rng = Rng(0x57a7_0002);
        let n = 2 * 256;
        let mut cpu = PoolSet::new(KvFormat::Q4_0, &q, p.shape.rows(p.pages)).unwrap();
        let mut cells = Vec::new();
        let (mut k_b, mut v_b) = (
            zeroed(&ctx, p.shape.q4_bytes(4) as usize),
            zeroed(&ctx, p.shape.q4_bytes(4) as usize),
        );
        let (table_b, ids_b) = (
            upload(&ctx, &i32_bytes(&table)),
            upload(&ctx, &i32_bytes(&[0, 3, 5, 7, 9, 12])),
        );
        for pos in 0..13i32 {
            let kc: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let vc: Vec<f32> = (0..n).map(|_| rng.unit()).collect();
            let step = upload(&ctx, &i32_bytes(&[pos, 0, 0, 0]));
            let (kb, vb) = (upload(&ctx, &f32_bytes(&kc)), upload(&ctx, &f32_bytes(&vc)));
            gpu.q4_append_step(&p, &mut k_b, &mut v_b, &table_b, &step, &kb, &vb)
                .unwrap();
            cells.push((pos, kc, vc));
        }
        let got_k = download(&k_b, p.shape.q4_bytes(4) as usize);
        let got_v = download(&v_b, p.shape.q4_bytes(4) as usize);
        // nvcc contracts a*b+c; the Fused model is the expectation, Separate the fallback we report.
        let mut which = "none";
        for (name, c) in [
            ("fused", Contraction::Fused),
            ("separate", Contraction::Separate),
        ] {
            let mut m = PoolSet::new(KvFormat::Q4_0, &q, p.shape.rows(p.pages)).unwrap();
            for (pos, kc, vc) in &cells {
                append_cell(
                    KvFormat::Q4_0,
                    &mut m,
                    None,
                    &table,
                    i64::from(*pos),
                    kc,
                    vc,
                    &q,
                    c,
                )
                .unwrap();
            }
            if m.k_q4 == got_k && m.v_q4 == got_v {
                which = name;
                cpu = m;
                break;
            }
        }
        assert_ne!(
            which, "none",
            "device Q4_0 pools differ from both contraction models"
        );
        println!("EXPERIMENTAL q4_append cells=13 matches={which}");
        // gather
        let ids = [0, 3, 5, 7, 9, 12];
        let step = upload(&ctx, &i32_bytes(&[0, 13, 0, 6]));
        let scratch = p.shape.gather_scratch_bytes(6) as usize;
        let (mut ks, mut vs) = (zeroed(&ctx, scratch), zeroed(&ctx, scratch));
        gpu.q4_gather_step(&p, &k_b, &v_b, &table_b, &ids_b, &step, 6, &mut ks, &mut vs)
            .unwrap();
        let want_k = gather_q4(&cpu.k_q4, &table, &ids, &q).unwrap();
        let got: Vec<u16> = download(&ks, scratch)
            .chunks(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(got, want_k, "gathered fp16 K bits");
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_keyless_route_matches_cpu() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(256 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::Keyless, Mode::KeylessVOnly);
        let mut rng = Rng(0x57a7_0003);
        let (tokens, heads) = (3usize, 4usize);
        let q0: Vec<f32> = (0..tokens * heads * 256).map(|_| rng.unit()).collect();
        let m: Vec<f32> = (0..heads * 256 * 256).map(|_| rng.unit() * 0.1).collect();
        let (mut q_b, m_b) = (upload(&ctx, &f32_bytes(&q0)), upload(&ctx, &f32_bytes(&m)));
        gpu.keyless_route_query(&mut q_b, &m_b, tokens as u64, heads as u64)
            .unwrap();
        let mut want = q0.clone();
        keyless::route_query(&mut want, &m, tokens, heads).unwrap();
        let got = download(&q_b, want.len() * 4);
        let mismatches = want
            .iter()
            .enumerate()
            .filter(|(i, w)| got[i * 4..i * 4 + 4] != w.to_le_bytes())
            .count();
        assert_eq!(mismatches, 0, "fmaf-ordered routing is bit-exact");
        println!("EXPERIMENTAL keyless_route tokens={tokens} heads={heads} mismatches=0");
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}

#[test]
#[ignore = "Root schedules the first experimental GPU gate after nvcc build and pin freeze"]
fn experimental_gpu_stream_resolve_copies_missed_blocks() {
    let driver = Driver::load().unwrap();
    let ctx = driver.device(0).unwrap().create_context(512 << 20).unwrap();
    {
        let gpu = open(&ctx, Program::KvStream, Mode::KvStreamed);
        let shape = KvShape::real();
        let q = QsaShapes::real();
        let (n_blocks, n_slots, n_q, cap) = (4096u64, 1024u64, 2u64, 64u64);
        let runs = stream_runs(&q, StreamFormat::F16);
        let mut rng = Rng(0x57a7_0004);
        let host_bytes: Vec<Vec<u8>> = runs
            .iter()
            .map(|(_, len)| (0..n_blocks * len).map(|_| rng.next() as u8).collect())
            .collect();
        let host: Vec<DeviceBuffer<'_>> = host_bytes.iter().map(|b| upload(&ctx, b)).collect();
        let mut slots: Vec<DeviceBuffer<'_>> = runs
            .iter()
            .map(|(_, len)| zeroed(&ctx, (n_slots * len) as usize))
            .collect();
        let mut page_table = upload(&ctx, &i32_bytes(&vec![-1; n_blocks as usize]));
        let mut slot_block = zeroed(&ctx, n_slots as usize * 4);
        let mut slot_stamp = zeroed(&ctx, n_slots as usize * 4);
        let mut slot_ref = zeroed(&ctx, n_slots as usize * 4);
        let mut ctl = zeroed(&ctx, CTL_INTS * 4);
        let mut miss_block = zeroed(&ctx, n_slots as usize * 4);
        let mut miss_slot = zeroed(&ctx, n_slots as usize * 4);
        let mut map = StreamMap {
            page_table: &mut page_table,
            slot_block: &mut slot_block,
            slot_stamp: &mut slot_stamp,
            slot_ref: &mut slot_ref,
            ctl: &mut ctl,
            miss_block: &mut miss_block,
            miss_slot: &mut miss_slot,
        };
        gpu.stream_reset(&mut map, n_blocks, n_slots).unwrap();
        // two queries, ascending cell ids; a cell is page_size = 4 per block
        let width = cap as i32;
        let mut ids = Vec::new();
        let mut steps = Vec::new();
        for qi in 0..n_q as i32 {
            ids.extend((0..cap as i32).map(|i| i * 4 + qi * 8));
            steps.extend([cap as i32 * 4, 0, 0, width]);
        }
        let (ids_b, steps_b) = (
            upload(&ctx, &i32_bytes(&ids)),
            upload(&ctx, &i32_bytes(&steps)),
        );
        let host_refs: Vec<&DeviceBuffer<'_>> = host.iter().collect();
        let mut slot_refs: Vec<&mut DeviceBuffer<'_>> = slots.iter_mut().collect();
        gpu.stream_resolve(
            &mut map,
            StreamFormat::F16,
            &shape,
            n_blocks,
            n_slots,
            &ids_b,
            &steps_b,
            n_q,
            cap,
            &host_refs,
            &mut slot_refs,
        )
        .unwrap();
        // CPU model: same distinct blocks, so the same miss count and a consistent residency map
        let mut cpu = CpuMap::new(n_blocks as usize, n_slots as usize);
        let report = cpu
            .resolve(
                &ids,
                &steps,
                n_q as usize,
                cap as usize,
                4,
                &leleka_experimental_ref::kv_stream::MissOrder::Canonical,
            )
            .expect("cpu resolve");
        let _ = report;
        let table = download(&*map.page_table, n_blocks as usize * 4);
        let table: Vec<i32> = table
            .chunks(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let resident: Vec<usize> = (0..n_blocks as usize).filter(|b| table[*b] >= 0).collect();
        assert_eq!(
            resident.len(),
            cpu.resident_blocks(),
            "same set of distinct blocks resident"
        );
        for b in resident {
            let slot = table[b] as usize;
            for (i, (_, len)) in runs.iter().enumerate() {
                let len = *len as usize;
                let got = download(&slots[i], (n_slots as usize) * len);
                assert_eq!(
                    &got[slot * len..(slot + 1) * len],
                    &host_bytes[i][b * len..(b + 1) * len],
                    "block {b} array {i}"
                );
            }
        }
        println!(
            "EXPERIMENTAL kv_stream resolve+copy resident={}",
            cpu.resident_blocks()
        );
        gpu.close().unwrap();
    }
    ctx.close().unwrap();
}
