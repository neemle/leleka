//! What a worker writes, as the gateway reads it: `T`, `PP`, `DONE`, `ERR` and the non-terminal metadata lines.

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Token(u32),
    PromptProgress { read: u64, total: u64 },
    Done(Done),
    Error(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Done {
    pub generated: u64,
    pub prompt_tokens: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: Finish,
    pub drafts_accepted: Option<u64>,
    pub drafts_offered: Option<u64>,
    pub reused: Option<u64>,
    pub expert_hits: Option<u64>,
    pub expert_lookups: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    Cancel,
}

impl Finish {
    /// The finish named by a `DONE` line word; the inverse of [`Finish::word`].
    pub fn from_word(word: &str) -> Option<Self> {
        [Self::Stop, Self::Length, Self::Cancel]
            .into_iter()
            .find(|finish| finish.word() == word)
    }

    /// The word the `DONE` line carries.
    pub fn word(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancel => "cancel",
        }
    }
}

pub fn parse_line(line: &str) -> Result<Option<Event>, String> {
    let line = line.trim_end_matches(['\r', '\n']);
    let Some((tag, rest)) = line.split_once(' ') else {
        return Err(format!("invalid engine line: {line}"));
    };
    match tag {
        "T" => Ok(Some(Event::Token(rest.parse().map_err(|_| "invalid T token id")?))),
        "PP" => parse_progress(rest).map(Some),
        "DONE" => Ok(Some(Event::Done(parse_done(rest)?))),
        "ERR" => Ok(Some(Event::Error(rest.to_owned()))),
        // Upstream announces prefix reuse both before and after prefill.
        // Final usage is reported by DONE; these are nonterminal metadata.
        "RESUME" | "REUSED" => {
            rest.parse::<u64>().map_err(|_| format!("invalid {tag} prefix count"))?;
            Ok(None)
        }
        "INFO" => Ok(None),
        _ => Err(format!("unknown engine line tag: {tag}")),
    }
}

fn parse_progress(rest: &str) -> Result<Event, String> {
    let fields: Vec<_> = rest.split_whitespace().collect();
    if fields.len() < 2 {
        return Err("invalid PP progress line".to_owned());
    }
    let read: u64 = fields[0].parse().map_err(|_| "invalid PP read count")?;
    let total: u64 = fields[1].parse().map_err(|_| "invalid PP total count")?;
    if read > total {
        return Err("PP read count exceeds total".to_owned());
    }
    Ok(Event::PromptProgress { read, total })
}

/// The whitespace-separated fields of a `DONE` line.
struct DoneFields<'a>(Vec<&'a str>);

impl DoneFields<'_> {
    fn count(&self, index: usize) -> Result<u64, String> {
        self.0[index]
            .parse()
            .map_err(|_| format!("invalid DONE count at field {index}"))
    }

    fn timing(&self, index: usize) -> Result<f64, String> {
        let value: f64 = self.0[index]
            .parse()
            .map_err(|_| format!("invalid DONE timing at field {index}"))?;
        if !value.is_finite() || value < 0.0 {
            return Err(format!("invalid DONE timing at field {index}"));
        }
        Ok(value)
    }

    fn done(&self, finish: Finish) -> Result<Done, String> {
        Ok(Done {
            generated: self.count(0)?,
            prompt_tokens: self.count(1)?,
            prompt_ms: self.timing(2)?,
            decode_ms: self.timing(3)?,
            finish,
            drafts_accepted: self.optional_count(5)?,
            drafts_offered: self.optional_count(6)?,
            reused: self.optional_count(7)?,
            expert_hits: self.optional_count(8)?,
            expert_lookups: self.optional_count(9)?,
        })
    }

    fn optional_count(&self, index: usize) -> Result<Option<u64>, String> {
        if self.0.len() > index {
            self.count(index).map(Some)
        } else {
            Ok(None)
        }
    }
}

fn parse_done(rest: &str) -> Result<Done, String> {
    let fields = DoneFields(rest.split_whitespace().collect());
    if fields.0.len() < 5 {
        return Err("DONE needs generated, prompt, timings, and finish".to_owned());
    }
    let finish = Finish::from_word(fields.0[4]).ok_or_else(|| format!("unknown DONE finish: {}", fields.0[4]))?;
    let done = fields.done(finish)?;
    if counters_inconsistent(&done) {
        return Err("inconsistent DONE counters".to_owned());
    }
    Ok(done)
}

fn counters_inconsistent(done: &Done) -> bool {
    done.drafts_accepted
        .zip(done.drafts_offered)
        .is_some_and(|(a, b)| a > b)
        || done.reused.is_some_and(|reused| reused > done.prompt_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_finish_word_round_trips_and_an_unknown_one_is_refused() {
        for finish in [Finish::Stop, Finish::Length, Finish::Cancel] {
            assert_eq!(Finish::from_word(finish.word()), Some(finish));
        }
        assert_eq!(Finish::from_word("stopped"), None);
        assert!(parse_line("DONE 1 2 1.0 3.0 stopped").is_err());
    }

    #[test]
    fn parses_current_and_older_done_lines() {
        let current = parse_line("DONE 12 300 45.1 88.2 stop 7 10 240 90 100 2 0 0.0\n")
            .unwrap()
            .unwrap();
        let Event::Done(done) = current else {
            panic!("expected DONE")
        };
        assert_eq!(done.finish, Finish::Stop);
        assert_eq!(done.drafts_accepted, Some(7));
        assert_eq!(done.reused, Some(240));
        assert_eq!(done.expert_hits, Some(90));
        assert_eq!(done.expert_lookups, Some(100));
        let Event::Done(older) = parse_line("DONE 2 4 1.0 3.0 length\n").unwrap().unwrap() else {
            panic!("expected DONE")
        };
        assert_eq!(older.reused, None);
        assert_eq!(older.finish, Finish::Length);
    }

    #[test]
    fn parses_tokens_progress_and_errors_without_losing_terminal_state() {
        assert_eq!(parse_line("T 123\n").unwrap(), Some(Event::Token(123)));
        assert_eq!(
            parse_line("PP 64 128 10 5.0\n").unwrap(),
            Some(Event::PromptProgress { read: 64, total: 128 })
        );
        assert_eq!(
            parse_line("ERR bad request\n").unwrap(),
            Some(Event::Error("bad request".into()))
        );
        assert_eq!(parse_line("INFO engine=0.1.8\n").unwrap(), None);
        assert_eq!(parse_line("RESUME 0\n").unwrap(), None);
        assert_eq!(parse_line("REUSED 262144\n").unwrap(), None);
        assert!(parse_line("RESUME -1").is_err());
        assert!(parse_line("REUSED 1 2").is_err());
        assert!(parse_line("REUSED 18446744073709551616").is_err());
        assert!(parse_line("UNKNOWN 0").is_err());
        assert!(parse_line("DONE 1 2 NaN 3 stop").is_err());
        assert!(parse_line("PP 129 128").is_err());
    }
}
