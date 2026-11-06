//! The block hash chain of the prefix cache (`docs/prefix-cache.md`, "Protocol").
//!
//! A prompt is cut into blocks of `block_tokens` tokens; the chain value after block `j` covers tokens
//! `0 .. (j + 1) * block_tokens` and depends on every one of them, so two prompts have the same value at block `j`
//! exactly when they share that whole prefix (up to a 64-bit collision, which the store rules out by also comparing
//! the tokens). A router that wants to know which runtime holds the longest prefix of a request computes the same
//! chain from the request's token ids and asks each runtime for the deepest value it knows
//! ([`super::summary::PrefixSummary::match_tokens`]); no runtime state is needed to compute it.
//!
//! The function is fixed by this file and by [`CHAIN_VERSION`]; changing either changes every value.

/// Version of the chain function, part of the summary's namespace so a router never mixes two functions.
pub const CHAIN_VERSION: u32 = 1;
/// Start value of the chain (the value "before block 0").
pub const CHAIN_SEED: u64 = 0x4C45_4C45_4B41_0001;

const K: u64 = 0x517C_C1B7_2722_0A95;

#[inline]
fn finalize(mut h: u64) -> u64 {
    // splitmix64 finalizer
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// The chain value after one more block of tokens.
#[inline]
pub fn chain_step(prev: u64, block: &[i32]) -> u64 {
    let mut h = prev;
    for &token in block {
        h = (h.rotate_left(5) ^ u64::from(token as u32)).wrapping_mul(K);
    }
    finalize(h ^ ((block.len() as u64) << 40))
}

/// The chain values after every FULL block of `tokens` (the partial tail has none).
pub fn chain(tokens: &[i32], block_tokens: usize) -> Vec<u64> {
    assert!(block_tokens > 0, "block_tokens must be positive");
    let mut out = Vec::with_capacity(tokens.len() / block_tokens);
    let mut prev = CHAIN_SEED;
    for block in tokens.chunks_exact(block_tokens) {
        prev = chain_step(prev, block);
        out.push(prev);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chain_covers_only_full_blocks_and_every_earlier_token() {
        let tokens: Vec<i32> = (0..100).collect();
        assert_eq!(chain(&tokens, 32).len(), 3);
        assert_eq!(chain(&tokens[..95], 32).len(), 2);
        assert_eq!(chain(&tokens[..63], 32).len(), 1);
        let a = chain(&tokens, 32);
        // a prefix of the same tokens gives the same values
        assert_eq!(chain(&tokens[..64], 32), a[..2]);
        // changing one token changes its block and every later one, never an earlier one
        let mut edited = tokens.clone();
        edited[40] += 1;
        let b = chain(&edited, 32);
        assert_eq!(a[0], b[0]);
        assert_ne!(a[1], b[1]);
        assert_ne!(a[2], b[2]);
        // the same block after different history differs
        let mut shifted = tokens.clone();
        shifted[0] += 1;
        let c = chain(&shifted, 32);
        assert!(a.iter().zip(&c).all(|(x, y)| x != y));
    }

    #[test]
    fn the_function_is_pinned() {
        // These values are the protocol: a router computes them independently.
        let tokens: Vec<i32> = (0..8).collect();
        assert_eq!(
            chain(&tokens, 4),
            vec![0x9e7feaf140c714d6, 0xcd122713bf23558d]
        );
    }

    #[test]
    fn negative_and_large_ids_hash_without_collisions_on_a_sweep() {
        let mut seen = std::collections::HashSet::new();
        for t in [-1, 0, 1, 248_319, i32::MAX, i32::MIN] {
            assert!(seen.insert(chain_step(CHAIN_SEED, &[t, 1, 2, 3])));
        }
        for len in 1..64usize {
            assert!(seen.insert(chain_step(CHAIN_SEED, &vec![7; len])));
        }
    }
}
