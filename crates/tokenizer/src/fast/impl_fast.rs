//! Moved out of the parent module by STRA-338: impl Fast.

#[allow(unused_imports)]
use super::*;

impl Fast {
    /// `None` when the vocabulary is not one the id-based merge reproduces exactly (see the module notes).
    pub fn build(
        vocab: &HashMap<String, u32>,
        merges: &[(String, String)],
        byte_chars: &[char; 256],
    ) -> Option<Self> {
        let mut byte_ids = [0u32; 256];
        for (byte, ch) in byte_chars.iter().enumerate() {
            byte_ids[byte] = *vocab.get(ch.to_string().as_str())?;
        }
        let mut pairs = PairTable::with_capacity(merges.len());
        let mut joined = String::new();
        for (rank, (left, right)) in merges.iter().enumerate() {
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            let merged = *vocab.get(joined.as_str())?;
            pairs.insert(
                *vocab.get(left.as_str())?,
                *vocab.get(right.as_str())?,
                u32::try_from(rank).ok()?,
                merged,
            );
        }
        let classes = Classes::new().ok()?;
        Some(Self {
            classes,
            pairs,
            byte_ids,
        })
    }

    /// Byte-level BPE of one pre-token.
    pub fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>, scratch: &mut Scratch) {
        if piece.len() == 1 {
            out.push(self.byte_ids[piece[0] as usize]);
            return;
        }
        let parts = &mut scratch.parts;
        let ranks = &mut scratch.ranks;
        parts.clear();
        parts.extend(piece.iter().map(|&byte| self.byte_ids[byte as usize]));
        if parts.len() > 48 {
            self.merge_long(parts);
            out.extend_from_slice(parts);
            return;
        }
        ranks.clear();
        for pair in parts.windows(2) {
            ranks.push(
                self.pairs
                    .get(pair[0], pair[1])
                    .map_or(NO_RANK, |(rank, _)| rank),
            );
        }
        loop {
            let mut best = NO_RANK;
            let mut at = 0;
            for (index, &rank) in ranks.iter().enumerate() {
                if rank < best {
                    best = rank;
                    at = index;
                }
            }
            if best == NO_RANK {
                break;
            }
            let (_, merged) = self
                .pairs
                .get(parts[at], parts[at + 1])
                .expect("ranked pair is in the table");
            parts[at] = merged;
            parts.remove(at + 1);
            ranks.remove(at);
            if at > 0 {
                ranks[at - 1] = self
                    .pairs
                    .get(parts[at - 1], parts[at])
                    .map_or(NO_RANK, |(rank, _)| rank);
            }
            if at + 1 < parts.len() {
                ranks[at] = self
                    .pairs
                    .get(parts[at], parts[at + 1])
                    .map_or(NO_RANK, |(rank, _)| rank);
            }
        }
        out.extend_from_slice(parts);
    }

    /// The linked-list and heap form for long pieces (the same merge order: lowest rank first, leftmost on ties).
    pub(super) fn merge_long(&self, parts: &mut Vec<u32>) {
        use std::{cmp::Reverse, collections::BinaryHeap};
        type MergeQueue = BinaryHeap<Reverse<(u32, u32, u32, u32, u32)>>;
        let n = parts.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<isize> = (0..n as isize).map(|i| i - 1).collect();
        let mut alive = vec![true; n];
        let mut version = vec![0u32; n];
        let mut queue: MergeQueue = BinaryHeap::new();
        let push = |queue: &mut MergeQueue,
                    parts: &[u32],
                    next: &[usize],
                    version: &[u32],
                    left: usize| {
            let right = next[left];
            if right < n
                && let Some((rank, _)) = self.pairs.get(parts[left], parts[right])
            {
                queue.push(Reverse((
                    rank,
                    left as u32,
                    right as u32,
                    version[left],
                    version[right],
                )));
            }
        };
        for left in 0..n.saturating_sub(1) {
            push(&mut queue, parts, &next, &version, left);
        }
        while let Some(Reverse((_, left, right, left_version, right_version))) = queue.pop() {
            let (left, right) = (left as usize, right as usize);
            if !alive[left]
                || !alive[right]
                || next[left] != right
                || version[left] != left_version
                || version[right] != right_version
            {
                continue;
            }
            let (_, merged) = self
                .pairs
                .get(parts[left], parts[right])
                .expect("queued pair is in the table");
            parts[left] = merged;
            alive[right] = false;
            next[left] = next[right];
            version[left] += 1;
            if next[left] < n {
                prev[next[left]] = left as isize;
            }
            push(&mut queue, parts, &next, &version, left);
            if prev[left] >= 0 {
                push(&mut queue, parts, &next, &version, prev[left] as usize);
            }
        }
        let mut result = Vec::with_capacity(n);
        let mut current = 0usize;
        while current < n {
            result.push(parts[current]);
            current = next[current];
        }
        *parts = result;
    }
}
