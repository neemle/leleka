//! STRA-329: a token's expert output must not depend on how many other tokens share its expert once the multi-token
//! kernels are in (from `STRATA_IQ_MT_MIN`, default 2 tokens; native_expert.cpp native_gu_rows "#152"). Checks every
//! gate/up x down pair, including the IQ2_XXS / IQ2_XS gate/up the KAB1 `ext` case set adds, at every token count
//! 2..=8: the first two tokens of a group of n tokens must equal, bit for bit, the same two tokens run as a group of
//! two. One token is excluded on purpose (ggml's per-token dot rounds differently, the very reason for the rule). Rust
//! only: no C++ reference, no GPU. Synthetic blobs: random codes, finite FP16 scales.  cargo test -p
//! leleka-native-cpu-expert --test token_count_invariance
use leleka_native_cpu_expert::{CpuPool, DownFormat, GateUpFormat, PreparedJob};

const H: usize = 2560;
const FF: usize = 640;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn gate_up_block(f: GateUpFormat) -> (usize, usize) {
    match f {
        GateUpFormat::Iq3Xxs => (256, 98),
        GateUpFormat::Iq3S => (256, 110),
        GateUpFormat::Iq2S => (256, 82),
        GateUpFormat::Iq4Xs => (256, 136),
        GateUpFormat::Q2_0 => (64, 18),
        GateUpFormat::Iq2Xxs => (256, 66),
        GateUpFormat::Iq2Xs => (256, 74),
    }
}
fn down_block(f: DownFormat) -> (usize, usize) {
    match f {
        DownFormat::Iq4Nl => (32, 18),
        DownFormat::Q2_0 => (64, 18),
    }
}

fn matrix(rng: &mut Rng, bytes: usize, block: usize) -> Vec<u8> {
    let mut out: Vec<u8> = (0..bytes).map(|_| rng.next() as u8).collect();
    for at in (0..bytes).step_by(block) {
        let exponent = 5 + (rng.next() % 5) as u16;
        let half = ((rng.next() & 1) as u16) << 15 | exponent << 10 | (rng.next() as u16 & 0x3ff);
        out[at..at + 2].copy_from_slice(&half.to_le_bytes());
    }
    out
}

fn run(
    pool: &mut CpuPool,
    gu: GateUpFormat,
    down: DownFormat,
    blobs: &[Vec<u8>; 3],
    tokens: &[f32],
    n: usize,
) -> Vec<f32> {
    let job = PreparedJob::new(
        gu,
        down,
        blobs[0].clone().into_boxed_slice(),
        blobs[1].clone().into_boxed_slice(),
        blobs[2].clone().into_boxed_slice(),
        tokens[..n * H].to_vec().into_boxed_slice(),
        n,
    )
    .expect("job");
    let done = pool
        .start(vec![job], 48 << 20)
        .expect("start")
        .join()
        .unwrap_or_else(|e| panic!("join {gu:?} + {down:?} n={n}: {e:?}"));
    done.into_iter().next().expect("one job").into_values().to_vec()
}

/// Random gate, up and down blobs of the pair (in that order).
fn random_blobs(rng: &mut Rng, gu: GateUpFormat, down: DownFormat) -> [Vec<u8>; 3] {
    let (gq, gb) = gate_up_block(gu);
    let (dq, db) = down_block(down);
    [matrix(rng, H / gq * gb * FF, gb), matrix(rng, H / gq * gb * FF, gb), matrix(rng, FF / dq * db * H, db)]
}

fn random_tokens(rng: &mut Rng) -> Vec<f32> {
    (0..8 * H).map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).collect()
}

/// The first two tokens of a group of `n` equal, bit for bit, the same two tokens run as a group of two.
fn assert_prefix_equal(wide: &[f32], base: &[f32], (gu, down): (GateUpFormat, DownFormat), n: usize) {
    for i in 0..2 * H {
        assert_eq!(
            wide[i].to_bits(),
            base[i].to_bits(),
            "{gu:?} + {down:?}: {n} tokens differ from 2 tokens at output {i}"
        );
    }
}

/// One format pair on fresh random blobs and tokens: every group size 3..=8 against the group of two.
fn check_pair(pool: &mut CpuPool, rng: &mut Rng, gu: GateUpFormat, down: DownFormat) {
    let blobs = random_blobs(rng, gu, down);
    let tokens = random_tokens(rng);
    let base = run(pool, gu, down, &blobs, &tokens, 2);
    for n in 3..=8 {
        let wide = run(pool, gu, down, &blobs, &tokens, n);
        assert_prefix_equal(&wide, &base, (gu, down), n);
    }
}

#[test]
fn the_first_two_tokens_do_not_depend_on_the_group_size() {
    let mut pool = CpuPool::new(1).expect("pool");
    let mut rng = Rng(0x0329_5eed_9e37_79b9);
    let gates = [
        GateUpFormat::Iq2Xxs,
        GateUpFormat::Iq2Xs,
        GateUpFormat::Iq3Xxs,
        GateUpFormat::Iq3S,
        GateUpFormat::Iq2S,
        GateUpFormat::Iq4Xs,
        GateUpFormat::Q2_0,
    ];
    for gu in gates {
        for down in [DownFormat::Iq4Nl, DownFormat::Q2_0] {
            check_pair(&mut pool, &mut rng, gu, down);
        }
    }
}
