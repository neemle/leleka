//! Building the `Fast` tables and merging one piece by rank: `build`, `encode_piece`, `merge_at`, `merge_long`, and the
//! `Links` list with its `MergeQueue` of candidate pairs.
//! A file of its own: the merge algorithm, apart from the types and fields in `fast.rs`.

use super::{Classes, Fast, HashMap, NO_RANK, PairTable, Scratch};
use crate::PreType;
use std::{cmp::Reverse, collections::BinaryHeap};

impl Fast {
    /// `None` when the vocabulary is not one the id-based merge reproduces exactly (see the module notes).
    pub fn build(
        vocab: &HashMap<String, u32>,
        merges: &[(String, String)],
        byte_chars: &[char; 256],
        pre: PreType,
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
            pairs.insert(*vocab.get(left.as_str())?, *vocab.get(right.as_str())?, u32::try_from(rank).ok()?, merged);
        }
        let classes = Classes::new().ok()?;
        let whole_pieces = if pre.takes_whole_pieces() { tokens_by_bytes(vocab, byte_chars) } else { HashMap::new() };
        Some(Self { classes, pairs, byte_ids, whole_pieces })
    }

    /// Byte-level BPE of one pre-token.
    pub fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>, scratch: &mut Scratch) {
        if piece.len() == 1 {
            out.push(self.byte_ids[piece[0] as usize]);
            return;
        }
        if let Some(&id) = self.whole_pieces.get(piece) {
            out.push(id);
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
            ranks.push(self.rank_of(pair[0], pair[1]));
        }
        while let Some(at) = lowest_rank(ranks) {
            self.merge_at(parts, ranks, at);
        }
        out.extend_from_slice(parts);
    }

    #[inline]
    fn rank_of(&self, left: u32, right: u32) -> u32 {
        self.pairs.get(left, right).map_or(NO_RANK, |(rank, _)| rank)
    }

    /// Join the pair at `at` and refresh the ranks of its two new neighbours.
    #[inline]
    fn merge_at(&self, parts: &mut Vec<u32>, ranks: &mut Vec<u32>, at: usize) {
        let (_, merged) = self.pairs.get(parts[at], parts[at + 1]).expect("ranked pair is in the table");
        parts[at] = merged;
        parts.remove(at + 1);
        ranks.remove(at);
        if at > 0 {
            ranks[at - 1] = self.rank_of(parts[at - 1], parts[at]);
        }
        if at + 1 < parts.len() {
            ranks[at] = self.rank_of(parts[at], parts[at + 1]);
        }
    }

    /// The linked-list and heap form for long pieces (the same merge order: lowest rank first, leftmost on ties).
    pub(super) fn merge_long(&self, parts: &mut Vec<u32>) {
        let n = parts.len();
        let mut links = Links::new(n);
        for left in 0..n.saturating_sub(1) {
            self.queue_pair(&mut links, parts, left);
        }
        while let Some(Reverse((_, left, right, left_version, right_version))) = links.queue.pop() {
            let (left, right) = (left as usize, right as usize);
            if links.is_stale(left, right, left_version, right_version) {
                continue;
            }
            let (_, merged) = self.pairs.get(parts[left], parts[right]).expect("queued pair is in the table");
            parts[left] = merged;
            links.absorb(left, right);
            self.queue_pair(&mut links, parts, left);
            let before = links.prev[left];
            if before >= 0 {
                self.queue_pair(&mut links, parts, before as usize);
            }
        }
        *parts = links.chain(parts);
    }

    fn queue_pair(&self, links: &mut Links, parts: &[u32], left: usize) {
        let right = links.next[left];
        if right < links.next.len()
            && let Some((rank, _)) = self.pairs.get(parts[left], parts[right])
        {
            links.queue.push(Reverse((rank, left as u32, right as u32, links.version[left], links.version[right])));
        }
    }
}

/// The first position holding the lowest rank, `None` when no pair can merge.
#[inline]
fn lowest_rank(ranks: &[u32]) -> Option<usize> {
    let mut best = NO_RANK;
    let mut at = 0;
    for (index, &rank) in ranks.iter().enumerate() {
        if rank < best {
            best = rank;
            at = index;
        }
    }
    (best != NO_RANK).then_some(at)
}

type MergeQueue = BinaryHeap<Reverse<(u32, u32, u32, u32, u32)>>;

/// The doubly linked list of pieces and the heap of candidate merges behind [`Fast::merge_long`].
struct Links {
    next: Vec<usize>,
    prev: Vec<isize>,
    alive: Vec<bool>,
    version: Vec<u32>,
    queue: MergeQueue,
}

impl Links {
    fn new(n: usize) -> Self {
        Self {
            next: (1..=n).collect(),
            prev: (0..n as isize).map(|i| i - 1).collect(),
            alive: vec![true; n],
            version: vec![0u32; n],
            queue: BinaryHeap::new(),
        }
    }

    /// A queued merge is stale when a neighbour was joined or removed after it was queued.
    fn is_stale(&self, left: usize, right: usize, left_version: u32, right_version: u32) -> bool {
        !self.alive[left]
            || !self.alive[right]
            || self.next[left] != right
            || self.version[left] != left_version
            || self.version[right] != right_version
    }

    /// Remove `right` from the list; `left` takes its place.
    fn absorb(&mut self, left: usize, right: usize) {
        self.alive[right] = false;
        self.next[left] = self.next[right];
        self.version[left] += 1;
        if self.next[left] < self.next.len() {
            self.prev[self.next[left]] = left as isize;
        }
    }

    fn chain(&self, parts: &[u32]) -> Vec<u32> {
        let n = parts.len();
        let mut result = Vec::with_capacity(n);
        let mut current = 0usize;
        while current < n {
            result.push(parts[current]);
            current = self.next[current];
        }
        result
    }
}

fn tokens_by_bytes(vocab: &HashMap<String, u32>, byte_chars: &[char; 256]) -> HashMap<Box<[u8]>, u32> {
    let bytes: HashMap<char, u8> = byte_chars.iter().zip(0..=u8::MAX).map(|(&ch, byte)| (ch, byte)).collect();
    vocab
        .iter()
        .filter_map(|(token, &id)| {
            let raw: Option<Box<[u8]>> = token.chars().map(|ch| bytes.get(&ch).copied()).collect();
            raw.map(|raw| (raw, id))
        })
        .collect()
}
