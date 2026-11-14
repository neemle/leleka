//! Where a tool-call parameter value ends. A value may quote another call (a file that documents the call format), so
//! `QuoteBalance` counts quoted openers and closers before a `</parameter>` decides whether it is the real close.

use super::QuoteBalance;

/// Where a parameter value in `text` (which starts at the value) ends, and whether the call's `</function>` was left
/// out. The value ends at the first `</parameter>` that is followed, after whitespace, by the next `<parameter=` or
/// `</function>`. The same text inside a value (a file that documents the call format) is part of the value, and so is
/// a close that belongs to a call the value itself quotes (upstream #4078): a `</parameter>` counts only when the
/// quoted openers (`<function=NAME>` followed by `<parameter=` or `</function>`) before it are no more than the
/// `</function>` closers before it. (A value that reopens its own parameter, `</parameter><parameter=NAME>` of the same
/// name, still ends at the first close: it is indistinguishable from a parameter written twice, which is refused as
/// `duplicate tool parameter`, not merged.) Only when no such close exists, and `closes_call` is set, a `</parameter>`
/// followed by `</tool_call>` ends the value and the call (the `</function>` was left out).
pub(super) fn find_parameter_end(text: &str, closes_call: bool) -> Option<(usize, bool)> {
    scan_parameter_end(text, false)
        .map(|at| (at, false))
        .or_else(|| {
            closes_call
                .then(|| scan_parameter_end(text, true).map(|at| (at, true)))
                .flatten()
        })
}

pub(super) fn scan_parameter_end(text: &str, call_close: bool) -> Option<usize> {
    let mut balance = QuoteBalance::new(text);
    let mut search = 0;
    while let Some(relative) = text[search..].find("</parameter>") {
        let at = search + relative;
        if balance.opened_before(at) <= balance.closed_before(at) {
            let after = text[at + "</parameter>".len()..].trim_start();
            if after.starts_with("<parameter=")
                || after.starts_with("</function>")
                || (call_close && after.starts_with("</tool_call>"))
            {
                return Some(at);
            }
        }
        search = at + 1;
    }
    None
}

impl<'a> QuoteBalance<'a> {
    pub(super) fn new(text: &'a str) -> Self {
        Self {
            text,
            opener_at: 0,
            openers: 0,
            closer_at: 0,
            closers: 0,
        }
    }

    /// The end of a quoted opener that starts at `start` (`<function=`), or `None` when it is not one.
    pub(super) fn opener_end(&self, start: usize) -> Option<usize> {
        let rest = &self.text[start + "<function=".len()..];
        let name = rest.find(|c: char| c == '<' || c == '>' || c.is_whitespace())?;
        if name == 0 || !rest[name..].starts_with('>') {
            return None;
        }
        let after = &rest[name + 1..];
        let follower = after.trim_start();
        let skipped = after.len() - follower.len();
        let token = if follower.starts_with("<parameter=") {
            "<parameter=".len()
        } else if follower.starts_with("</function>") {
            "</function>".len()
        } else {
            return None;
        };
        Some(start + "<function=".len() + name + 1 + skipped + token)
    }

    /// Quoted openers that end at or before `at`.
    pub(super) fn opened_before(&mut self, at: usize) -> usize {
        while let Some(relative) = self.text[self.opener_at..].find("<function=") {
            let start = self.opener_at + relative;
            match self.opener_end(start) {
                Some(end) if end <= at => {
                    self.openers += 1;
                    self.opener_at = end;
                }
                Some(_) => break,
                None if start + "<function=".len() > at => break,
                None => self.opener_at = start + 1,
            }
        }
        self.openers
    }

    /// `</function>` closers that end at or before `at`.
    pub(super) fn closed_before(&mut self, at: usize) -> usize {
        while let Some(relative) = self.text[self.closer_at..].find("</function>") {
            let end = self.closer_at + relative + "</function>".len();
            if end > at {
                break;
            }
            self.closers += 1;
            self.closer_at = end;
        }
        self.closers
    }
}
