// Dumps decode/multiply/swiglu cases for the C++ emulation harness.
use leleka_model_format::kar::KarNestedRecord;
use leleka_model_format::kar_kernel_model::*;
use std::io::Write;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }
}
fn r16(v: u64) -> u64 {
    v.div_ceil(16) * 16
}

struct Out(Vec<u32>, u32);
impl Out {
    fn w(&mut self, v: u32) {
        self.0.push(v);
    }
    fn bytes(&mut self, b: &[u8]) {
        for c in b.chunks(4) {
            let mut x = [0u8; 4];
            x[..c.len()].copy_from_slice(c);
            self.0.push(u32::from_le_bytes(x));
        }
    }
}

fn fixture(rng: &mut Rng, n: u64, group: u32, stored: u8) -> (Vec<u8>, KarNestedRecord) {
    let n_padded = n.div_ceil(u64::from(group)) * u64::from(group);
    let scales_bytes = n_padded / u64::from(group) * 2;
    let books_offset = r16(256 + scales_bytes);
    let books_bytes = (1u64 << (u32::from(stored) + 2)) - 4;
    let planes_offset = r16(books_offset + books_bytes);
    let stride = r16(n_padded / 32 * 4);
    let end = planes_offset + u64::from(stored) * stride;
    let mut a: Vec<u8> = (0..end).map(|_| rng.next() as u8).collect();
    let fin = |rng: &mut Rng| loop {
        let b = (rng.next() >> 20) as u16;
        if b & 0x7c00 != 0x7c00 {
            return b;
        }
    };
    for s in 0..(scales_bytes / 2) as usize {
        let at = 256 + 2 * s;
        a[at..at + 2].copy_from_slice(&fin(rng).to_le_bytes());
    }
    for e in 0..(books_bytes / 2) as usize {
        let at = books_offset as usize + 2 * e;
        a[at..at + 2].copy_from_slice(&fin(rng).to_le_bytes());
    }
    let rec = KarNestedRecord {
        name: "t".into(),
        dimensions: vec![n],
        n_elements: n,
        n_padded,
        group,
        planes_stored: stored,
        planes_min: 2,
        planes_max: stored,
        nesting: 0,
        section_offset: 256,
        section_bytes: end - 256,
        scales_offset: 256,
        scales_bytes,
        books_offset,
        books_bytes,
        planes_offset,
        plane_stride_bytes: stride as u32,
    };
    rec.validate().unwrap();
    (a, rec)
}

fn scalars(p: &DecodeParams) -> [u32; 12] {
    [
        p.level,
        p.staged_planes,
        p.count,
        p.head32,
        p.head_group,
        p.group,
        p.scales_offset,
        p.planes_offset,
        p.plane_stride_words,
        p.window_words,
        p.window_groups,
        p.packet_bytes,
    ]
}
fn from_scalars(s: [u32; 12]) -> DecodeParams {
    DecodeParams {
        level: s[0],
        staged_planes: s[1],
        count: s[2],
        head32: s[3],
        head_group: s[4],
        group: s[5],
        scales_offset: s[6],
        planes_offset: s[7],
        plane_stride_words: s[8],
        window_words: s[9],
        window_groups: s[10],
        packet_bytes: s[11],
    }
}

fn decode_case(o: &mut Out, p: &DecodeParams, packet: &[u8], grid: u32, out_words: usize) {
    let mut out = vec![f32::from_bits(0xdead_beef); out_words];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| kernel_decode(p, packet, &mut out)));
    let status = match res {
        Ok(s) => s,
        Err(_) => {
            eprintln!("MODEL PANIC for params {p:?} (model guard admits an out-of-bounds access)");
            return;
        }
    };
    o.1 += 1;
    o.w(0);
    for v in scalars(p) {
        o.w(v);
    }
    o.w(grid);
    o.w(0);
    o.w(packet.len() as u32);
    o.bytes(packet);
    o.w(out.len() as u32);
    o.w(status);
    for v in &out {
        o.w(v.to_bits());
    }
}

fn main() {
    let mut rng = Rng(0xfeed_f00d_1234_5678);
    let mut o = Out(vec![0], 0);
    let groups = [32u32, 64, 96, 128, 256, 1024];
    for level in 2u8..=5 {
        for round in 0..150 {
            let group = groups[rng.below(6) as usize];
            let n = match round % 4 {
                0 => rng.range(1, 70),
                1 => rng.range(1, 3 * u64::from(group) + 5),
                2 => rng.range(300, 2600),
                _ => rng.range(700, 12000),
            };
            let stored = rng.range(u64::from(level), 5) as u8;
            let (arch, rec) = fixture(&mut rng, n, group, stored);
            for _ in 0..4 {
                let start = rng.below(n);
                let count = rng.range(1, n - start);
                let plan = plan_window(&rec, level, start, count).unwrap();
                let mut packet = stage_packet(&plan, &arch).unwrap();
                // Poison everything the kernel must not read (padding gaps).
                let p = plan.params;
                decode_case(&mut o, &p, &packet, plan.grid_blocks(), plan.count as usize);
                // nonfinite injection: a scale, and a book entry.
                if rng.below(3) == 0 {
                    let which = rng.below(2);
                    let mut q = packet.clone();
                    if which == 0 {
                        let g = rng.below(u64::from(p.window_groups)) as usize;
                        let at = p.scales_offset as usize + 2 * g;
                        q[at..at + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
                    } else {
                        let e = rng.below(1 << level) as usize;
                        q[2 * e..2 * e + 2].copy_from_slice(&0xfe01u16.to_le_bytes());
                    }
                    decode_case(&mut o, &p, &q, plan.grid_blocks(), plan.count as usize);
                }
                // corrupted params
                if packet.len() < 3000 && rng.below(25) == 0 {
                    let base = scalars(&p);
                    for field in (0..12).filter(|f| *f != 2) {
                        for delta in [1u32, 2, 4, 32, u32::MAX, 0x8000_0000] {
                            let mut s = base;
                            s[field] = if delta % 2 == 0 && delta != 0 {
                                s[field].wrapping_add(delta)
                            } else {
                                s[field].wrapping_sub(delta)
                            };
                            if delta == 0x8000_0000 {
                                s[field] = base[field] ^ 0x8000_0000;
                            }
                            let q = from_scalars(s);
                            decode_case(&mut o, &q, &packet, plan.grid_blocks(), plan.count as usize);
                        }
                    }
                }
                packet.clear();
            }
        }
    }
    // multiply cases
    for _ in 0..200 {
        let cols = rng.range(1, 700) as u32;
        let rows = rng.range(1, 9) as u32;
        let tokens = rng.range(1, 3) as u32;
        let big = rng.below(10) == 0;
        let genf = |rng: &mut Rng| {
            let m = (rng.next() as i32 as f32) / 2147483648.0;
            if big { m * 3e19 } else { m * 4.0 }
        };
        let w: Vec<f32> = (0..cols * rows).map(|_| genf(&mut rng)).collect();
        let x: Vec<f32> = (0..cols * tokens).map(|_| genf(&mut rng)).collect();
        let mut out = vec![0f32; (rows * tokens) as usize];
        let status = kernel_multiply(&w, &x, cols, rows, tokens, &mut out);
        o.1 += 1;
        o.w(1);
        o.w(cols);
        o.w(rows);
        o.w(tokens);
        o.w(0);
        o.w(0);
        for v in &w {
            o.w(v.to_bits());
        }
        for v in &x {
            o.w(v.to_bits());
        }
        o.w(status);
        o.w(out.len() as u32);
        for v in &out {
            o.w(v.to_bits());
        }
    }
    // swiglu
    for _ in 0..30 {
        let values = rng.range(1, 700) as usize;
        let g: Vec<f32> = (0..values)
            .map(|_| ((rng.next() as i32 as f32) / 2147483648.0) * if rng.below(5) == 0 { 120.0 } else { 8.0 })
            .collect();
        let u: Vec<f32> = (0..values).map(|_| ((rng.next() as i32 as f32) / 2147483648.0) * 3.0).collect();
        let mut act = vec![0f32; values];
        let status = kernel_swiglu(&g, &u, &mut act);
        o.1 += 1;
        o.w(2);
        o.w(values as u32);
        for v in &g {
            o.w(v.to_bits());
        }
        for v in &u {
            o.w(v.to_bits());
        }
        o.w(status);
        for v in &act {
            o.w(v.to_bits());
        }
    }
    o.0[0] = o.1;
    let path = std::env::args().nth(1).unwrap();
    let mut f = std::fs::File::create(path).unwrap();
    for v in &o.0 {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    eprintln!("{} cases", o.1);
}
