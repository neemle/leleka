//! Literal stop markers in a text stream that arrives in arbitrary pieces.
//!
//! The stdio engine reports token ids, so the control plane ends a generation at the id of
//! `<|im_end|>` or `<|endoftext|>`. A text-level engine never shows ids: the same markers can only
//! be recognised in the text, possibly split across deltas. [`LiteralStops`] withholds the longest
//! tail that could still become a marker, emits everything before a marker, and drops the marker
//! and whatever follows it. Not a port of Original code: the Original reads ids.
//!
//! A model that spells a marker with ordinary byte tokens is cut as well; a text stream cannot tell
//! the special token from its spelling.

/// What one delta produced.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Piece {
    /// Text that is safe to deliver now.
    pub emit: String,
    /// A marker was found: nothing more may be delivered and the generation should be cancelled.
    pub stopped: bool,
}

#[derive(Debug, Clone)]
pub struct LiteralStops {
    markers: Vec<String>,
    held: String,
    stopped: bool,
}

impl LiteralStops {
    /// Markers must be nonempty.
    pub fn new(markers: &[&str]) -> Self {
        assert!(markers.iter().all(|m| !m.is_empty()));
        Self {
            markers: markers.iter().map(|m| (*m).to_owned()).collect(),
            held: String::new(),
            stopped: false,
        }
    }

    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// The earliest marker in the held text, if any.
    fn earliest_marker(&self) -> Option<usize> {
        self.markers
            .iter()
            .filter_map(|marker| self.held.find(marker.as_str()))
            .min()
    }

    /// Length of the longest tail of the held text that is a proper prefix of some marker.
    fn held_tail(&self) -> usize {
        let mut keep = 0;
        for marker in &self.markers {
            let longest = (1..marker.len())
                .rev()
                .filter(|n| marker.is_char_boundary(*n))
                .find(|n| self.held.ends_with(&marker[..*n]));
            keep = keep.max(longest.unwrap_or(0));
        }
        keep
    }

    /// Feed the next delta. After a stop, later deltas produce nothing.
    pub fn push(&mut self, text: &str) -> Piece {
        if self.stopped {
            return Piece {
                emit: String::new(),
                stopped: true,
            };
        }
        self.held.push_str(text);
        if let Some(at) = self.earliest_marker() {
            let emit = self.held[..at].to_owned();
            self.held.clear();
            self.stopped = true;
            return Piece { emit, stopped: true };
        }
        // Keep the longest tail that is a proper prefix of some marker.
        let split = self.held.len() - self.held_tail();
        let emit = self.held[..split].to_owned();
        self.held.drain(..split);
        Piece { emit, stopped: false }
    }

    /// The generation ended without a marker: whatever was withheld was ordinary text.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MARKERS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

    fn run(pieces: &[&str]) -> (String, bool) {
        let mut stops = LiteralStops::new(&MARKERS);
        let mut out = String::new();
        for piece in pieces {
            let result = stops.push(piece);
            out.push_str(&result.emit);
            if result.stopped {
                return (out, true);
            }
        }
        out.push_str(&stops.finish());
        (out, false)
    }

    #[test]
    fn text_without_a_marker_passes_through_unchanged() {
        assert_eq!(run(&["Hello ", "world"]), ("Hello world".into(), false));
        assert_eq!(run(&[]), (String::new(), false));
    }

    #[test]
    fn a_marker_in_one_delta_cuts_the_text_before_it() {
        assert_eq!(run(&["abc<|im_end|>def"]), ("abc".into(), true));
        assert_eq!(run(&["<|endoftext|>"]), (String::new(), true));
    }

    #[test]
    fn a_marker_split_at_every_position_is_found() {
        let text = "ok<|im_end|>tail";
        for cut in 1..text.len() {
            let (left, right) = text.split_at(cut);
            assert_eq!(run(&[left, right]), ("ok".into(), true), "cut {cut}");
        }
        for cut in 1..text.len() - 1 {
            for second in cut + 1..text.len() {
                let pieces = [&text[..cut], &text[cut..second], &text[second..]];
                assert_eq!(run(&pieces), ("ok".into(), true), "cuts {cut},{second}");
            }
        }
    }

    #[test]
    fn a_withheld_prefix_that_never_completes_is_delivered_in_order() {
        assert_eq!(run(&["a<|im", "x b"]), ("a<|imx b".into(), false));
        assert_eq!(run(&["a<|", "|", ">"]), ("a<||>".into(), false));
        // The generation ends while a prefix is held: it was ordinary text.
        assert_eq!(run(&["a<|im_e"]), ("a<|im_e".into(), false));
        // A longer lookalike is not a marker.
        assert_eq!(run(&["<|im_end|"]), ("<|im_end|".into(), false));
    }

    #[test]
    fn the_earliest_marker_wins_and_later_deltas_are_ignored() {
        let mut stops = LiteralStops::new(&MARKERS);
        let piece = stops.push("x<|endoftext|>y<|im_end|>");
        assert_eq!(
            piece,
            Piece {
                emit: "x".into(),
                stopped: true
            }
        );
        assert!(stops.stopped());
        assert_eq!(stops.push("more").emit, "");
        assert_eq!(stops.finish(), "");
    }

    #[test]
    fn multibyte_text_before_a_held_prefix_is_not_split() {
        assert_eq!(run(&["жук<", "|im_end|>"]), ("жук".into(), true));
        assert_eq!(run(&["日本<|"]), ("日本<|".into(), false));
        let mut stops = LiteralStops::new(&MARKERS);
        assert_eq!(stops.push("é<|").emit, "é");
    }
}
