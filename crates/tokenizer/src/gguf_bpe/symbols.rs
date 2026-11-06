//! The doubly linked list of symbols behind `GgufBpe::merge_piece`.

pub(super) struct Symbols {
    pub(super) prev: Vec<usize>,
    pub(super) next: Vec<usize>, // n marks the end
    alive: Vec<bool>,
}

impl Symbols {
    pub(super) fn new(n: usize) -> Self {
        Self {
            prev: (0..n).map(|i| i.wrapping_sub(1)).collect(),
            next: (1..=n).collect(),
            alive: vec![true; n],
        }
    }

    /// Whether the pair starting at `left` is gone: a symbol died since the pair was queued.
    pub(super) fn is_stale(&self, left: usize, right: usize) -> bool {
        !self.alive[left] || right >= self.next.len() || !self.alive[right]
    }

    /// Join `right` into `left`.
    pub(super) fn absorb(&mut self, left: usize, right: usize) {
        self.alive[right] = false;
        self.next[left] = self.next[right];
        if self.next[right] < self.next.len() {
            self.prev[self.next[right]] = left;
        }
    }

    pub(super) fn collect_into(&self, ids: &[u32], out: &mut Vec<u32>) {
        let mut i = 0;
        while i < ids.len() {
            out.push(ids[i]);
            i = self.next[i];
        }
    }
}
