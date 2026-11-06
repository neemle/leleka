//! The live mode: replay against a running control plane.

use super::*;

/// The key (read from a file, never printed), the model name and the output cap of the `--live` requests.
fn set_live_credentials(args: &[String]) {
    let key = std::fs::read_to_string(arg(args, "--key-file").expect("--key-file"))
        .expect("key file")
        .trim()
        .to_owned();
    AUTH.set(key).ok();
    MODEL
        .set(arg(args, "--model").unwrap_or_else(|| "qwen-iq3".into()))
        .ok();
    MAX_OUTPUT.store(
        arg(args, "--max-output-tokens")
            .and_then(|v| v.parse().ok())
            .unwrap_or(48),
        Ordering::Relaxed,
    );
}

async fn connect_all(urls: &[String]) -> Vec<TcpStream> {
    let mut conns = Vec::new();
    for url in urls {
        let address = url.trim_start_matches("http://").trim_end_matches('/');
        let conn = TcpStream::connect(address).await.expect("connect");
        conn.set_nodelay(true).unwrap();
        conns.push(conn);
    }
    conns
}

/// `--first-round R`, or the round whose prompt is closest to `--size N` tokens.
async fn first_live_round(
    conn: &mut TcpStream,
    session: &Session,
    args: &[String],
    turns: usize,
) -> usize {
    match arg(args, "--first-round").and_then(|v| v.parse::<usize>().ok()) {
        Some(round) => round,
        None => {
            let size: usize = arg(args, "--size")
                .and_then(|v| v.parse().ok())
                .unwrap_or(60000);
            closest_round(conn, session, size, turns).await
        }
    }
}

fn print_live_line((turn, round): (usize, usize), arm: &str, body_len: usize, reply: &Reply) {
    let ms = |a: u64, b: u64| b.saturating_sub(a) as f64 / 1e6;
    println!(
        "LIVE {}",
        json!({
            "turn": turn, "round": round, "arm": arm, "status": reply.status, "terminal": reply.terminal,
            "body_bytes": body_len, "sent_unix_ms": reply.sent_unix_ms as u64,
            "done_unix_ms": reply.done_unix_ms as u64,
            "first_byte_ms": ms(reply.t_sent, reply.t_first_byte), "created_ms": ms(reply.t_sent, reply.t_created),
            "ttft_ms": ms(reply.t_sent, reply.t_first_delta), "total_ms": ms(reply.t_sent, reply.t_completed),
            "input_tokens": reply.usage.0, "cached_tokens": reply.usage.1,
        })
    );
}

/// `--live URL[,URL2]`: the same requests against servers that are already running (a real engine behind them),
/// alternating between the URLs turn by turn so that both see the same conversation and the engine the same sequence of
/// prompts. One JSON line per turn on stdout (`LIVE {...}`); the join with the servers' `STRATA_STAGE_TRACE=log` lines
/// is done by scripts/cp/live_report.py.
///
/// `--key-file F --model M --size N | --first-round R --turns T --max-output-tokens K --names a,b`
pub(super) async fn live(targets: &str, session: Session, args: &[String]) {
    set_live_credentials(args);
    let urls: Vec<String> = targets.split(',').map(str::to_owned).collect();
    let names: Vec<String> = arg(args, "--names")
        .map(|v| v.split(',').map(str::to_owned).collect())
        .unwrap_or_else(|| (0..urls.len()).map(|i| format!("arm{i}")).collect());
    let turns: usize = arg(args, "--turns")
        .and_then(|v| v.parse().ok())
        .unwrap_or(24);
    let mut conns = connect_all(&urls).await;
    let first = first_live_round(&mut conns[0], &session, args, turns).await;
    let first = first.min(session.rounds.len().saturating_sub(turns));
    eprintln!("live: {turns} turns from round {first}, arms {names:?}");
    for turn in 0..turns {
        let round = first + turn;
        if round >= session.rounds.len() {
            break;
        }
        let arm = turn % urls.len();
        let body = body_at(&session, round, true);
        let reply = request(&mut conns[arm], "/v1/responses", &body, true).await;
        print_live_line((turn, round), &names[arm], body.len(), &reply);
        std::io::stdout().flush().ok();
    }
}
