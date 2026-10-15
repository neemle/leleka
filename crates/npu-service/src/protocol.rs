//! The line protocol between the client and the service (docs/npu-service.md).
//!
//! Client to service: `PING`, `MM <tensor> <expert|-> <rows> <in_offset> <out_offset>`, `BATCH <n>` followed by
//! `n` `MM` lines, `QUIT`.
//! Service to client: `READY <device name>` once at start, then `PONG`, `OK <micros> <bucket> <shifted>` or `ERR <message>`
//! per line. Offsets are byte offsets into the shared region; activations and results are half floats.

use crate::engine::{Done, Product};

#[derive(Debug, Eq, PartialEq)]
pub enum Command {
    Ping,
    Product(Product),
    Quit,
    /// `BATCH <n>`: the next `n` lines are `MM` commands, run in order with the weights of each prepared
    /// while the previous one runs; one reply line per product follows.
    Batch(usize),
}

pub fn parse(line: &str) -> Result<Command, String> {
    let mut fields = line.split_whitespace();
    match fields.next() {
        Some("PING") => Ok(Command::Ping),
        Some("QUIT") => Ok(Command::Quit),
        Some("BATCH") => fields
            .next()
            .and_then(|n| n.parse().ok())
            .map(Command::Batch)
            .ok_or_else(|| "BATCH needs a count".to_owned()),
        Some("MM") => {
            let name = fields.next().ok_or("MM needs a tensor name")?.to_owned();
            let expert = match fields.next().ok_or("MM needs an expert or -")? {
                "-" => None,
                e => Some(e.parse().map_err(|_| format!("bad expert {e}"))?),
            };
            let mut number = |what: &str| -> Result<usize, String> {
                fields
                    .next()
                    .and_then(|f| f.parse().ok())
                    .ok_or_else(|| format!("MM needs {what}"))
            };
            let rows = number("a row count")?;
            let in_offset = number("an input offset")?;
            let out_offset = number("an output offset")?;
            Ok(Command::Product(Product {
                name,
                expert,
                rows,
                in_offset,
                out_offset,
            }))
        }
        Some(other) => Err(format!("unknown command {other}")),
        None => Err("empty command".into()),
    }
}

pub fn ready_line(device_name: &str) -> String {
    format!("READY {device_name}")
}

pub fn ok_line(done: Done) -> String {
    format!(
        "OK {} {} {}",
        done.micros,
        done.bucket,
        u8::from(done.shifted)
    )
}

pub fn err_line(message: &str) -> String {
    format!("ERR {}", message.replace(['\r', '\n'], " "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_parse_with_and_without_an_expert() {
        assert_eq!(
            parse("MM blk.3.attn_q.weight - 512 0 4096").unwrap(),
            Command::Product(Product {
                name: "blk.3.attn_q.weight".into(),
                expert: None,
                rows: 512,
                in_offset: 0,
                out_offset: 4096
            })
        );
        let Command::Product(p) = parse("MM blk.0.ffn_down_exps.weight 31 7 100 200").unwrap()
        else {
            panic!("not a product")
        };
        assert_eq!(p.expert, Some(31));
        assert_eq!((p.rows, p.in_offset, p.out_offset), (7, 100, 200));
    }

    #[test]
    fn other_commands_and_errors() {
        assert_eq!(parse("PING").unwrap(), Command::Ping);
        assert_eq!(parse("QUIT").unwrap(), Command::Quit);
        assert_eq!(parse("BATCH 12").unwrap(), Command::Batch(12));
        assert!(parse("BATCH x").is_err());
        assert!(parse("MM x - 1 2").is_err());
        assert!(parse("MM x e 1 2 3").is_err());
        assert!(parse("NOPE").is_err());
        assert!(parse("").is_err());
    }

    #[test]
    fn replies_stay_on_one_line() {
        assert_eq!(err_line("a\nb"), "ERR a b");
        assert_eq!(
            ok_line(Done {
                micros: 12,
                bucket: 64,
                shifted: false
            }),
            "OK 12 64 0"
        );
    }
}
