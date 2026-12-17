//! What a socket is given, and what makes the server close it.
use crate::{
    app::AppState,
    status_page::{SOCKET_PATH, handshake, hub::MAX_SOCKETS, socket::MAX_CLIENT_MESSAGE},
};

use super::{Raw, WS_ACCEPT, WS_KEY, joined, sample_at, serve, until};

#[test]
fn the_handshake_answers_the_vector_the_rfc_gives() {
    assert_eq!(handshake::accept(WS_KEY).unwrap(), WS_ACCEPT);
    for wrong in ["", "short", "dGhlIHNhbXBsZSBub25jZQ", "dGhlIHNhbXBsZSBub25jZQ==!", "dGhlIHNhbXBsZSBub25jZQ== "] {
        assert!(handshake::accept(wrong).is_none(), "{wrong} was accepted");
    }
}

/// The SHA-1 and base64 of an independent implementation, so a wrong round is not hidden by the vector of
/// the protocol example.
#[test]
fn the_hash_and_the_coding_match_an_independent_implementation() {
    assert_eq!(hex::encode(handshake::sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
    assert_eq!(hex::encode(handshake::sha1(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
    assert_eq!(hex::encode(handshake::sha1(&[0x61; 64])), "0098ba824b5c16427bd7a1122a5a442a25ec644d");
    assert_eq!(handshake::base64(b""), "");
    assert_eq!(handshake::base64(b"f"), "Zg==");
    assert_eq!(handshake::base64(b"fo"), "Zm8=");
    assert_eq!(handshake::base64(b"foo"), "Zm9v");
    assert_eq!(handshake::base64(&[0xff, 0xef, 0xbe]), "/+++");
}

#[tokio::test]
async fn a_socket_is_given_the_history_and_then_every_new_sample() {
    let state = AppState::default();
    state.services.stats.publish(&sample_at(1_000));
    let (base, server) = serve(state.clone()).await;
    let mut socket = joined(&base).await;
    state.services.stats.publish(&sample_at(2_000));
    let live = socket.text().await;
    assert_eq!(live["t"], "sample");
    assert_eq!(live["s"]["at_ms"], 2_000);
    assert_eq!(state.services.stats.history().len(), 2, "the ring did not keep both samples");
    server.abort();
}

#[tokio::test]
async fn a_finished_request_is_pushed_as_its_own_event() {
    let state = AppState::default();
    let sampler = tokio::spawn(crate::status_page::sampler_run(state.clone()));
    let (base, server) = serve(state.clone()).await;
    let mut socket = joined(&base).await;
    // The first sample means the sampler is running and has taken the sequence number it starts from, so the
    // row pushed now is one it has not seen.
    assert_eq!(until(&mut socket, "sample").await["t"], "sample");
    state.services.request_metrics.rows().push(crate::request_log::Row {
        at_ms: 5_000,
        outcome: crate::request_log::Outcome::Stop,
        error_class: crate::request_log::ErrorClass::None,
        prompt_tokens: Some(120),
        cached_tokens: Some(40),
        output_tokens: Some(7),
        queue_ms: Some(3),
        ttft_ms: Some(25),
        prefill_tps: Some(4_000.0),
        decode_tps: Some(90.0),
        total_ms: 400,
        restart: false,
    });
    let event = until(&mut socket, "request").await;
    assert_eq!(event["r"]["outcome"], "stop");
    assert_eq!(event["r"]["cached_tokens"], 40);
    sampler.abort();
    server.abort();
}

#[tokio::test]
async fn a_ping_is_answered_and_anything_else_closes_the_socket() {
    let (base, server) = serve(AppState::default()).await;
    let mut socket = joined(&base).await;
    socket.frame(0x9, b"keep").await;
    let (opcode, echoed) = socket.message().await;
    assert_eq!(opcode, 0xA, "a ping was not answered with a pong");
    assert_eq!(echoed, b"keep");
    socket.frame(0x1, b"ping").await;
    assert_eq!(socket.message().await.0, 0xA, "the page's own keepalive was not answered");
    socket.frame(0x1, b"unload the model").await;
    let (opcode, _) = socket.message().await;
    assert_eq!(opcode, 0x8, "a client message that is not a ping did not close the socket");
    server.abort();
}

#[tokio::test]
async fn a_client_message_bigger_than_the_limit_closes_the_socket() {
    let (base, server) = serve(AppState::default()).await;
    let mut socket = joined(&base).await;
    socket.frame(0x1, &vec![b'x'; MAX_CLIENT_MESSAGE + 1]).await;
    let (opcode, _) = socket.message().await;
    assert_eq!(opcode, 0x8, "an over-large message was not closed out");
    server.abort();
}

/// A frame that is not masked, or not whole, is not what a client is allowed to send.
#[tokio::test]
async fn a_frame_broken_against_the_protocol_closes_the_socket() {
    let (base, server) = serve(AppState::default()).await;
    let mut socket = joined(&base).await;
    socket.write(&[0x01, 0x00]).await;
    let (opcode, _) = socket.message().await;
    assert_eq!(opcode, 0x8, "an unmasked frame was not closed out");
    server.abort();
}

#[tokio::test]
async fn the_server_stops_at_its_socket_limit() {
    let state = AppState::default();
    let (base, server) = serve(state.clone()).await;
    let mut open = Vec::new();
    for _ in 0..MAX_SOCKETS {
        open.push(joined(&base).await);
    }
    let (_, head) = Raw::upgrade(&base, SOCKET_PATH).await;
    assert!(head.contains("503"), "an extra socket was let in: {head}");
    assert_eq!(state.services.stats.sockets(), MAX_SOCKETS, "a socket that joined was not counted");
    drop(open);
    server.abort();
}

/// A client that never reads must not hold the server: the hub skips its frames, and the other client still
/// is served.
#[tokio::test]
async fn a_client_that_does_not_read_does_not_hold_the_server() {
    let state = AppState::default();
    let (base, server) = serve(state.clone()).await;
    let _slow = joined(&base).await;
    let mut quick = joined(&base).await;
    for at in 0..200u64 {
        state.services.stats.publish(&sample_at(1_000 + at));
    }
    let frame = quick.text().await;
    assert_eq!(frame["t"], "sample", "the reading client was not served");
    assert!(state.services.stats.history().len() <= 201, "the ring grew past its bound");
    server.abort();
}

#[tokio::test]
async fn stopping_the_service_closes_every_socket() {
    let state = AppState::default();
    let (base, server) = serve(state.clone()).await;
    let mut socket = joined(&base).await;
    state.services.stats.close_all();
    let (opcode, _) = socket.message().await;
    assert_eq!(opcode, 0x8, "the socket was not told the service is going away");
    let (_, head) = Raw::upgrade(&base, SOCKET_PATH).await;
    assert!(head.contains("503"), "a socket was let in after the service began to stop: {head}");
    server.abort();
}
