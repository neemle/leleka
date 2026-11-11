//! A minimal HTTP/1.1 GET against a loopback address. The readiness probes need nothing more, and a hand-written
//! client keeps TLS, redirects and proxies out of a path that must only ever talk to 127.0.0.1.
use std::{net::SocketAddr, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    time::timeout,
};

const MAX_RESPONSE: usize = 64 * 1024;

#[derive(Debug, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub body: String,
}

/// `GET path` with an optional bearer token. Errors are plain strings that never contain the token.
pub async fn get(
    address: SocketAddr,
    path: &str,
    bearer: Option<&str>,
    limit: Duration,
) -> Result<Response, String> {
    let call = LoopbackRequest {
        method: "GET",
        path,
        bearer,
        body: None,
    };
    request(address, call, limit).await
}

/// `POST path` with a JSON body.
pub async fn post_json(
    address: SocketAddr,
    path: &str,
    bearer: Option<&str>,
    body: &str,
    limit: Duration,
) -> Result<Response, String> {
    let call = LoopbackRequest {
        method: "POST",
        path,
        bearer,
        body: Some(body),
    };
    request(address, call, limit).await
}

/// What one request says: the method and path, the bearer token and the JSON body when there are any.
#[derive(Clone, Copy)]
struct LoopbackRequest<'a> {
    method: &'a str,
    path: &'a str,
    bearer: Option<&'a str>,
    body: Option<&'a str>,
}

async fn request(
    address: SocketAddr,
    call: LoopbackRequest<'_>,
    limit: Duration,
) -> Result<Response, String> {
    if !address.ip().is_loopback() {
        return Err("readiness probes talk to loopback addresses only".into());
    }
    let path = call.path;
    if !path.starts_with('/') || path.bytes().any(|b| b <= b' ' || b == 0x7f) {
        return Err("invalid request path".into());
    }
    let exchange = async {
        let mut stream = TcpStream::connect(address)
            .await
            .map_err(|e| e.to_string())?;
        let request = request_text(address, call);
        stream
            .write_all(request.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        let raw = read_limited(&mut stream).await?;
        parse_response(&raw)
    };
    timeout(limit, exchange)
        .await
        .map_err(|_| "request timed out".to_owned())?
}

/// The request head (and the JSON body when there is one) as HTTP/1.1 text.
fn request_text(address: SocketAddr, call: LoopbackRequest<'_>) -> String {
    let LoopbackRequest {
        method,
        path,
        bearer,
        body,
    } = call;
    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nAccept: application/json\r\n"
    );
    if let Some(token) = bearer {
        request.push_str(&format!("Authorization: Bearer {token}\r\n"));
    }
    if let Some(body) = body {
        request.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        ));
    }
    request.push_str("\r\n");
    if let Some(body) = body {
        request.push_str(body);
    }
    request
}

/// Everything the peer sends until it closes, at most [`MAX_RESPONSE`] bytes.
async fn read_limited(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let count = stream.read(&mut chunk).await.map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..count]);
        if raw.len() > MAX_RESPONSE {
            return Err("response exceeds 64 KiB".to_owned());
        }
    }
    Ok(raw)
}

pub fn parse_response(raw: &[u8]) -> Result<Response, String> {
    let text = String::from_utf8_lossy(raw);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or("malformed HTTP response")?;
    let status_line = head.lines().next().ok_or("empty HTTP response")?;
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/1.") {
        return Err("not an HTTP/1.x response".into());
    }
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or("malformed status line")?;
    let chunked = head.lines().any(|l| {
        l.to_ascii_lowercase().starts_with("transfer-encoding:")
            && l.to_ascii_lowercase().contains("chunked")
    });
    let body = if chunked {
        dechunk(body)
    } else {
        body.to_owned()
    };
    Ok(Response { status, body })
}

fn dechunk(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body;
    while let Some((size_line, after)) = rest.split_once("\r\n") {
        let Ok(size) = usize::from_str_radix(size_line.split(';').next().unwrap_or("").trim(), 16)
        else {
            break;
        };
        if size == 0 || after.len() < size {
            break;
        }
        out.push_str(&after[..size]);
        rest = after[size..].trim_start_matches("\r\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    #[test]
    fn parses_plain_and_chunked_bodies() {
        let plain = parse_response(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}").unwrap();
        assert_eq!(
            plain,
            Response {
                status: 200,
                body: "{}".into()
            }
        );
        let chunked = parse_response(
            b"HTTP/1.1 503 Service Unavailable\r\nTransfer-Encoding: \
            chunked\r\n\r\n5\r\nhello\r\n4\r\n abc\r\n0\r\n\r\n",
        )
        .unwrap();
        assert_eq!((chunked.status, chunked.body.as_str()), (503, "hello abc"));
        assert!(parse_response(b"garbage").is_err());
        assert!(parse_response(b"SMTP/1.0 200\r\n\r\n").is_err());
    }

    fn serve_one_ready_response(listener: TcpListener) -> tokio::task::JoinHandle<String> {
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = vec![0u8; 2048];
            let count = stream.read(&mut buffer).await.unwrap();
            let request = String::from_utf8_lossy(&buffer[..count]).into_owned();
            let body = r#"{"ready":true}"#;
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            request
        })
    }

    #[tokio::test]
    async fn gets_json_from_a_local_listener_and_sends_the_bearer_header() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = serve_one_ready_response(listener);
        let response = get(address, "/ready", Some("tok-123"), Duration::from_secs(5))
            .await
            .unwrap();
        assert_eq!(
            (response.status, response.body.as_str()),
            (200, r#"{"ready":true}"#)
        );
        let request = server.await.unwrap();
        assert!(
            request.starts_with("GET /ready HTTP/1.1\r\n")
                && request.contains("Authorization: Bearer tok-123\r\n")
        );
    }

    #[tokio::test]
    async fn refuses_remote_addresses_bad_paths_and_reports_refused_connections() {
        let remote: SocketAddr = "10.0.0.1:80".parse().unwrap();
        assert!(
            get(remote, "/", None, Duration::from_secs(1))
                .await
                .unwrap_err()
                .contains("loopback")
        );
        let local: SocketAddr = "127.0.0.1:9".parse().unwrap();
        assert!(
            get(local, "/a b", None, Duration::from_secs(1))
                .await
                .is_err()
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let closed = listener.local_addr().unwrap();
        drop(listener);
        assert!(
            get(
                closed,
                "/",
                Some("secret-token-value"),
                Duration::from_secs(2)
            )
            .await
            .is_err()
        );
    }
}
