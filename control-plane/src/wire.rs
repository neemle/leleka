//! Typed boundary for the resident Strata `--serve` stdin/stdout protocol.

#[derive(Debug, Clone, PartialEq)]
pub struct Generate {
    pub token_ids: Vec<u32>,
    pub max_new: u32,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
}

impl Generate {
    pub fn line(&self) -> Result<String, &'static str> {
        if self.token_ids.is_empty() || self.max_new == 0 {
            return Err("GEN needs prompt tokens and a positive max_new");
        }
        if self
            .temperature
            .is_some_and(|value| !value.is_finite() || !(0.0..=2.0).contains(&value))
        {
            return Err("temperature must be finite and between 0 and 2");
        }
        if self
            .top_p
            .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err("top_p must be finite and between 0 and 1");
        }
        let mut line = format!("GEN {}", self.max_new);
        if let Some(value) = self.temperature.filter(|value| *value > 0.0) {
            line.push_str(&format!(" temperature={value}"));
        }
        if let Some(value) = self.top_p.filter(|value| *value < 1.0) {
            line.push_str(&format!(" top_p={value}"));
        }
        line.push(' ');
        for (index, id) in self.token_ids.iter().enumerate() {
            if index > 0 {
                line.push(',');
            }
            line.push_str(&id.to_string());
        }
        line.push('\n');
        Ok(line)
    }
}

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

pub fn parse_line(line: &str) -> Result<Option<Event>, String> {
    let line = line.trim_end_matches(['\r', '\n']);
    let Some((tag, rest)) = line.split_once(' ') else {
        return Err(format!("invalid engine line: {line}"));
    };
    match tag {
        "T" => Ok(Some(Event::Token(
            rest.parse().map_err(|_| "invalid T token id")?,
        ))),
        "PP" => {
            let fields: Vec<_> = rest.split_whitespace().collect();
            if fields.len() < 2 {
                return Err("invalid PP progress line".to_owned());
            }
            let read: u64 = fields[0].parse().map_err(|_| "invalid PP read count")?;
            let total: u64 = fields[1].parse().map_err(|_| "invalid PP total count")?;
            if read > total {
                return Err("PP read count exceeds total".to_owned());
            }
            Ok(Some(Event::PromptProgress { read, total }))
        }
        "DONE" => Ok(Some(Event::Done(parse_done(rest)?))),
        "ERR" => Ok(Some(Event::Error(rest.to_owned()))),
        // Upstream announces prefix reuse both before and after prefill.
        // Final usage is reported by DONE; these are nonterminal metadata.
        "RESUME" | "REUSED" => {
            rest.parse::<u64>()
                .map_err(|_| format!("invalid {tag} prefix count"))?;
            Ok(None)
        }
        "INFO" => Ok(None),
        _ => Err(format!("unknown engine line tag: {tag}")),
    }
}

fn parse_done(rest: &str) -> Result<Done, String> {
    let fields: Vec<_> = rest.split_whitespace().collect();
    if fields.len() < 5 {
        return Err("DONE needs generated, prompt, timings, and finish".to_owned());
    }
    let count = |index: usize| -> Result<u64, String> {
        fields[index]
            .parse()
            .map_err(|_| format!("invalid DONE count at field {index}"))
    };
    let timing = |index: usize| -> Result<f64, String> {
        let value: f64 = fields[index]
            .parse()
            .map_err(|_| format!("invalid DONE timing at field {index}"))?;
        if !value.is_finite() || value < 0.0 {
            return Err(format!("invalid DONE timing at field {index}"));
        }
        Ok(value)
    };
    let optional_count = |index: usize| -> Result<Option<u64>, String> {
        if fields.len() > index {
            count(index).map(Some)
        } else {
            Ok(None)
        }
    };
    let finish = match fields[4] {
        "stop" => Finish::Stop,
        "length" => Finish::Length,
        "cancel" => Finish::Cancel,
        other => return Err(format!("unknown DONE finish: {other}")),
    };
    let done = Done {
        generated: count(0)?,
        prompt_tokens: count(1)?,
        prompt_ms: timing(2)?,
        decode_ms: timing(3)?,
        finish,
        drafts_accepted: optional_count(5)?,
        drafts_offered: optional_count(6)?,
        reused: optional_count(7)?,
        expert_hits: optional_count(8)?,
        expert_lookups: optional_count(9)?,
    };
    if done
        .drafts_accepted
        .zip(done.drafts_offered)
        .is_some_and(|(a, b)| a > b)
        || done
            .reused
            .is_some_and(|reused| reused > done.prompt_tokens)
    {
        return Err("inconsistent DONE counters".to_owned());
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_line_uses_upstream_sampling_spelling() {
        let request = Generate {
            token_ids: vec![101, 42, 7],
            max_new: 256,
            temperature: Some(0.7),
            top_p: Some(0.9),
        };
        assert_eq!(
            request.line().unwrap(),
            "GEN 256 temperature=0.7 top_p=0.9 101,42,7\n"
        );
        assert!(
            Generate {
                token_ids: vec![],
                ..request
            }
            .line()
            .is_err()
        );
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
            Some(Event::PromptProgress {
                read: 64,
                total: 128
            })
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
