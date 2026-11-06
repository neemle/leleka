//! Byte-pair merging of one word by rank scan or by heap.

#[allow(unused_imports)]
use super::*;

impl Tokenizer {
    pub(super) fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut offset = 0;
        for found in self.pattern.find_iter(text) {
            let piece = found?;
            if piece.start() != offset || piece.end() == offset {
                return Err("qwen35 pre-tokenizer left an unmatched text span".into());
            }
            let mapped: String = piece
                .as_str()
                .as_bytes()
                .iter()
                .map(|byte| self.byte_chars[*byte as usize])
                .collect();
            let parts = if mapped.chars().count() > 64 {
                self.bpe_heap(&mapped)
            } else {
                self.bpe_scan(&mapped)
            };
            for token in parts {
                ids.push(
                    *self
                        .vocab
                        .get(&token)
                        .ok_or("BPE produced a token outside the vocabulary")?,
                );
            }
            offset = piece.end();
        }
        if offset != text.len() {
            return Err("qwen35 pre-tokenizer left an unmatched text suffix".into());
        }
        Ok(ids)
    }

    pub(super) fn rank(&self, left: &str, right: &str) -> Option<usize> {
        self.ranks.get(&pair_key(left, right)).copied()
    }

    pub(super) fn bpe_scan(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(|ch| ch.to_string()).collect();
        while parts.len() > 1 {
            let mut best = None;
            for index in 0..parts.len() - 1 {
                if let Some(rank) = self.rank(&parts[index], &parts[index + 1])
                    && best.is_none_or(|(_, current)| rank < current)
                {
                    best = Some((index, rank));
                }
            }
            let Some((index, _)) = best else { break };
            let right = parts.remove(index + 1);
            parts[index].push_str(&right);
        }
        parts
    }

    pub(super) fn bpe_heap(&self, word: &str) -> Vec<String> {
        let mut nodes: Vec<Node> = word
            .chars()
            .enumerate()
            .map(|(index, ch)| Node {
                text: ch.to_string(),
                prev: index.checked_sub(1),
                next: Some(index + 1),
                version: 0,
                alive: true,
            })
            .collect();
        if let Some(last) = nodes.last_mut() {
            last.next = None;
        }
        let mut heap = BinaryHeap::new();
        for left in 0..nodes.len().saturating_sub(1) {
            self.push_pair(&nodes, left, &mut heap);
        }
        while let Some(Reverse((_, left, right, left_version, right_version))) = heap.pop() {
            if !nodes[left].alive
                || !nodes[right].alive
                || nodes[left].next != Some(right)
                || nodes[left].version != left_version
                || nodes[right].version != right_version
            {
                continue;
            }
            let successor = nodes[right].next;
            let merged = std::mem::take(&mut nodes[right].text);
            nodes[left].text.push_str(&merged);
            nodes[left].next = successor;
            nodes[left].version += 1;
            nodes[right].alive = false;
            if let Some(next) = successor {
                nodes[next].prev = Some(left);
            }
            self.push_pair(&nodes, left, &mut heap);
            if let Some(prev) = nodes[left].prev {
                self.push_pair(&nodes, prev, &mut heap);
            }
        }
        let mut parts = Vec::new();
        let mut current = (!nodes.is_empty()).then_some(0);
        while let Some(index) = current {
            parts.push(std::mem::take(&mut nodes[index].text));
            current = nodes[index].next;
        }
        parts
    }

    pub(super) fn push_pair(&self, nodes: &[Node], left: usize, heap: &mut BinaryHeap<Reverse<HeapEntry>>) {
        if let Some(right) = nodes[left].next
            && let Some(rank) = self.rank(&nodes[left].text, &nodes[right].text)
        {
            heap.push(Reverse((rank, left, right, nodes[left].version, nodes[right].version)));
        }
    }
}

pub(super) type HeapEntry = (usize, usize, usize, u64, u64);

pub(super) struct Node {
    pub(super) text: String,
    pub(super) prev: Option<usize>,
    pub(super) next: Option<usize>,
    pub(super) version: u64,
    pub(super) alive: bool,
}

pub(super) fn pair_key(left: &str, right: &str) -> String {
    let mut key = String::with_capacity(left.len() + right.len() + 1);
    key.push_str(left);
    key.push('\0');
    key.push_str(right);
    key
}
