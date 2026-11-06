//! What the gateway sends a CPU worker: `GEN`, `STOP`, `QUIT` (the subset of the Original's keys it supports).

#[derive(Clone, Debug, PartialEq)]
pub struct Generate {
    pub max_new: u32,
    pub temperature: f64,
    pub top_p: f64,
    pub seed: Option<u64>,
    pub prompt: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    Generate(Generate),
    Stop,
    Quit,
}

/// Parse one input line. Errors are the text of the `ERR` line to answer with.
pub fn parse_command(line: &str) -> Result<Command, String> {
    let line = line.trim_end_matches(['\r', '\n']).trim();
    match line {
        "STOP" => return Ok(Command::Stop),
        "QUIT" => return Ok(Command::Quit),
        _ => {}
    }
    let mut fields = line.split_whitespace();
    if fields.next() != Some("GEN") {
        return Err(format!("unknown command: {line}"));
    }
    let max_new: u32 = fields
        .next()
        .and_then(|f| f.parse().ok())
        .filter(|n| *n > 0)
        .ok_or("GEN needs a positive max_new")?;
    let (options, ids) = parse_options(fields)?;
    let prompt = parse_prompt(ids.ok_or("GEN needs prompt tokens")?)?;
    Ok(Command::Generate(Generate {
        max_new,
        temperature: options.temperature,
        top_p: options.top_p,
        seed: options.seed,
        prompt,
    }))
}

/// The options and the token list (if any) among the fields after `max_new`.
fn parse_options<'a>(fields: impl Iterator<Item = &'a str>) -> Result<(GenOptions, Option<&'a str>), String> {
    let mut options = GenOptions {
        temperature: 0.0,
        top_p: 1.0,
        seed: None,
    };
    let mut ids = None;
    for field in fields {
        if let Some((key, value)) = field.split_once('=') {
            options.apply(key, value)?;
        } else if ids.is_none() {
            ids = Some(field);
        } else {
            return Err("GEN has more than one token list".into());
        }
    }
    Ok((options, ids))
}

/// The `key=value` options of a `GEN` line.
struct GenOptions {
    temperature: f64,
    top_p: f64,
    seed: Option<u64>,
}

impl GenOptions {
    fn apply(&mut self, key: &str, value: &str) -> Result<(), String> {
        let number = || {
            value
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| format!("invalid {key} value"))
        };
        match key {
            "temperature" => {
                self.temperature = number()?;
                if !(0.0..=2.0).contains(&self.temperature) {
                    return Err("temperature must be between 0 and 2".into());
                }
            }
            "top_p" => {
                self.top_p = number()?;
                if !(0.0..=1.0).contains(&self.top_p) {
                    return Err("top_p must be between 0 and 1".into());
                }
            }
            "seed" => {
                self.seed = Some(value.parse::<u64>().map_err(|_| "invalid seed value".to_owned())?);
            }
            other => return Err(format!("unknown GEN option: {other}")),
        }
        Ok(())
    }
}

/// The comma-separated token ids of a `GEN` line.
fn parse_prompt(ids: &str) -> Result<Vec<u32>, String> {
    let prompt = ids
        .split(',')
        .map(|id| id.parse::<u32>().map_err(|_| format!("invalid token id: {id}")))
        .collect::<Result<Vec<_>, _>>()?;
    if prompt.is_empty() {
        return Err("GEN needs prompt tokens".into());
    }
    Ok(prompt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gen_lines_parse_in_the_format_the_control_plane_writes() {
        assert_eq!(
            parse_command("GEN 256 temperature=0.7 top_p=0.9 101,42,7\n"),
            Ok(Command::Generate(Generate {
                max_new: 256,
                temperature: 0.7,
                top_p: 0.9,
                seed: None,
                prompt: vec![101, 42, 7]
            }))
        );
        assert_eq!(
            parse_command("GEN 1 5\r\n"),
            Ok(Command::Generate(Generate {
                max_new: 1,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                prompt: vec![5]
            }))
        );
        let Ok(Command::Generate(g)) = parse_command("GEN 4 seed=77 temperature=1 1,2") else {
            panic!("seed option");
        };
        assert_eq!(g.seed, Some(77));
    }

    #[test]
    fn bad_commands_are_answered_with_a_reason() {
        for bad in [
            "",
            "HELLO",
            "GEN",
            "GEN 0 1,2",
            "GEN x 1,2",
            "GEN 5",
            "GEN 5 1,x",
            "GEN 5 1,2 3,4",
            "GEN 5 temperature=3 1",
            "GEN 5 temperature=nan 1",
            "GEN 5 top_p=1.5 1",
            "GEN 5 seed=-1 1",
            "GEN 5 colour=red 1",
            "GEN 5 ,",
        ] {
            assert!(parse_command(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn stop_and_quit_are_recognized() {
        assert_eq!(parse_command("STOP\n"), Ok(Command::Stop));
        assert_eq!(parse_command("QUIT"), Ok(Command::Quit));
    }
}
