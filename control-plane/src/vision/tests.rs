//! Tests of the encoder client against the fake `strata-vision` script (moved out of vision.rs, STRA-338 S7).

use super::*;
use std::os::unix::fs::PermissionsExt;

fn fake(dir: &Path, mode: &str) -> VisionConfig {
    let exe = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake_vision.sh");
    let wrapper = dir.join(format!("vision-{mode}.sh"));
    std::fs::write(
        &wrapper,
        format!(
            "#!/bin/sh\nexec '{}' {mode} '{}' \"$@\"\n",
            exe.display(),
            dir.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
    VisionConfig {
        exe: wrapper,
        mmproj: "/m/mmproj.gguf".into(),
        model: "/m/model.gguf".into(),
        gpu: false,
        threads: None,
        max_tokens: None,
        cuda_device: None,
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("strata-vision-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn png(tag: u8) -> Vec<u8> {
    let mut data = b"\x89PNG\r\n\x1a\n".to_vec();
    data.push(tag);
    data
}

fn data_url(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::from("data:image/png;base64,");
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, b)| n | u32::from(*b) << (16 - 8 * i));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A fully set configuration: GPU on, six threads, a token cap and CUDA device 2.
fn gpu_config() -> VisionConfig {
    VisionConfig {
        exe: "/bin/strata-vision".into(),
        mmproj: "/m/p.gguf".into(),
        model: "/m/t.gguf".into(),
        gpu: true,
        threads: Some(6),
        max_tokens: Some(1024),
        cuda_device: Some(2),
    }
}

fn assert_gpu_arguments(config: &VisionConfig) {
    assert_eq!(
        config.args(),
        [
            "--mmproj",
            "/m/p.gguf",
            "--model",
            "/m/t.gguf",
            "--gpu",
            "--threads",
            "6",
            "--max-tokens",
            "1024"
        ]
    );
}

fn assert_gpu_environment(config: &VisionConfig) {
    assert_eq!(
        config.env(),
        vec![
            ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".to_owned()),
            ("CUDA_VISIBLE_DEVICES", "2".to_owned())
        ]
    );
}

#[test]
fn arguments_and_environment_follow_the_python_server() {
    let mut config = gpu_config();
    assert_gpu_arguments(&config);
    assert_gpu_environment(&config);
    config.gpu = false;
    config.threads = Some(0);
    config.max_tokens = None;
    config.cuda_device = None;
    assert_eq!(
        config.args(),
        ["--mmproj", "/m/p.gguf", "--model", "/m/t.gguf"]
    );
    assert!(config.env().is_empty());
    assert!(
        serde_json::from_str::<VisionConfig>(r#"{"exe":"a","mmproj":"b","model":"c","x":1}"#)
            .is_err()
    );
}

#[tokio::test]
async fn sources_load_like_the_python_server() {
    let dir = scratch("load");
    let file = dir.join("a.png");
    std::fs::write(&file, png(1)).unwrap();
    assert_eq!(Vision::load(file.to_str().unwrap()).await.unwrap(), png(1));
    assert_eq!(
        Vision::load(&format!("file://{}", file.display()))
            .await
            .unwrap(),
        png(1)
    );
    assert_eq!(Vision::load(&data_url(&png(2))).await.unwrap(), png(2));
    let nothing = "an image must be a data: URL, an http(s) URL or a local file path";
    for source in ["", "nope.png", dir.to_str().unwrap()] {
        assert_eq!(
            Vision::load(source).await.unwrap_err(),
            VisionError::Invalid(nothing.into())
        );
    }
    assert_eq!(
        Vision::load("data:image/png;base64,QQ").await.unwrap_err(),
        VisionError::Invalid("Incorrect padding".into())
    );
    assert!(matches!(
        Vision::load("data:image/png").await,
        Err(VisionError::Invalid(_))
    ));
    assert!(Vision::normalize(b"RIFF....WEBP".to_vec()).is_err());
    assert_eq!(Vision::normalize(png(3)).unwrap(), png(3));
}

/// Answer two requests with a PNG (200, then 404) and return the `user-agent` line of each.
async fn serve_pictures(listener: tokio::net::TcpListener) -> Vec<String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut agents = Vec::new();
    for status in ["200 OK", "404 Not Found"] {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut buffer = vec![0u8; 4096];
        let n = socket.read(&mut buffer).await.unwrap();
        agents.push(
            String::from_utf8_lossy(&buffer[..n])
                .lines()
                .find(|l| l.to_ascii_lowercase().starts_with("user-agent"))
                .unwrap_or("")
                .to_owned(),
        );
        let body = png(9);
        let head = format!(
            "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        socket.write_all(head.as_bytes()).await.unwrap();
        socket.write_all(&body).await.unwrap();
    }
    agents
}

#[tokio::test]
async fn http_images_are_fetched_with_the_strata_agent() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/pic.png", listener.local_addr().unwrap());
    let server = tokio::spawn(serve_pictures(listener));
    assert_eq!(Vision::load(&url).await.unwrap(), png(9));
    assert!(matches!(Vision::load(&url).await, Err(VisionError::Invalid(m)) if m.contains("404")));
    assert!(server.await.unwrap().iter().all(|a| a.ends_with("strata")));
}

/// Encode two pictures and one repeat: the repeat is answered from the cache, so the encoder ran twice.
async fn encode_with_cache(vision: &Vision, dir: &Path) -> (Encoded, Encoded) {
    let a = vision.encode(&data_url(&png(1))).await.unwrap();
    let b = vision.encode(&data_url(&png(2))).await.unwrap();
    let again = vision.encode(&data_url(&png(1))).await.unwrap();
    assert_eq!((a.tokens, b.tokens), (6, 6));
    assert_eq!(a, again, "the same picture is encoded once");
    assert_ne!(a.path, b.path);
    let log = std::fs::read_to_string(dir.join("enc.log")).unwrap();
    assert_eq!(log.lines().count(), 2);
    (a, b)
}

/// Combining a, b, a concatenates their embedding files in that order; the file goes with its `Keep`.
async fn assert_combined_in_prompt_order(vision: &Vision, a: &Encoded, b: &Encoded) {
    // The fake writes one SVE1 record whose first float carries the image's first byte count.
    let (combined, keep) = vision
        .combine(&[a.clone(), b.clone(), a.clone()])
        .await
        .unwrap();
    let one = std::fs::read(&a.path).unwrap();
    let two = std::fs::read(&b.path).unwrap();
    let mut want = one.clone();
    want.extend(&two);
    want.extend(&one);
    assert_eq!(std::fs::read(&combined).unwrap(), want);
    let parsed = policy::parse_embeddings(&want, 4).unwrap();
    assert_eq!(parsed.images.len(), 3);
    assert_eq!((parsed.images[0].nx, parsed.images[0].ny), (3, 2));
    drop(keep);
    assert!(
        !combined.exists(),
        "the per-request file goes with the request"
    );
}

#[tokio::test]
async fn encoding_caches_by_content_and_combines_in_prompt_order() {
    let dir = scratch("encode");
    let vision = Vision::start(fake(&dir, "ok")).await.unwrap();
    assert!(vision.alive().await);
    let (a, b) = encode_with_cache(&vision, &dir).await;
    assert_combined_in_prompt_order(&vision, &a, &b).await;
    // The temporary image is gone once its reply arrived.
    assert!(std::fs::read_dir(vision.dir()).unwrap().all(|e| {
        let name = e.unwrap().file_name().into_string().unwrap();
        !name.ends_with(".img")
    }));
    vision.close().await;
    assert!(!vision.alive().await);
}

#[tokio::test]
async fn encoder_errors_and_death_are_reported_like_the_python_server() {
    let dir = scratch("err");
    let vision = Vision::start(fake(&dir, "err")).await.unwrap();
    assert_eq!(
        vision.encode(&data_url(&png(1))).await.unwrap_err(),
        VisionError::Invalid("the image could not be read: cannot read the image".into())
    );
    vision.close().await;
    let dir = scratch("die");
    let vision = Vision::start(fake(&dir, "die")).await.unwrap();
    assert_eq!(
        vision.encode(&data_url(&png(1))).await.unwrap_err(),
        VisionError::Invalid("the image could not be read: the vision encoder stopped".into())
    );
    assert!(!vision.alive().await, "the process ended");
    assert!(std::fs::read_dir(vision.dir()).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .into_string()
            .unwrap()
            .ends_with(".img")
    }));
    let dir = scratch("bad");
    match Vision::start(fake(&dir, "badready")).await {
        Err(VisionError::Failed(m)) => assert_eq!(m, "the vision encoder did not start: NOPE"),
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[tokio::test]
async fn unload_keeps_the_cache_and_restart_starts_the_encoder_again() {
    let dir = scratch("unload");
    let vision = Vision::start(fake(&dir, "ok")).await.unwrap();
    let first = vision.encode(&data_url(&png(5))).await.unwrap();
    vision.unload().await;
    assert!(!vision.alive().await);
    // cached images need no process
    assert_eq!(vision.encode(&data_url(&png(5))).await.unwrap(), first);
    vision.ensure_running().await.unwrap();
    assert!(vision.alive().await);
    vision.ensure_running().await.unwrap();
    vision.encode(&data_url(&png(6))).await.unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.join("starts.log"))
            .unwrap()
            .lines()
            .count(),
        2
    );
    vision.close().await;
}

#[tokio::test]
async fn the_cache_evicts_the_oldest_image_and_its_file() {
    let dir = scratch("evict");
    let vision = Vision::start(fake(&dir, "ok")).await.unwrap();
    let mut first = None;
    for tag in 0..=CACHE_LIMIT as u8 {
        let encoded = vision.encode(&data_url(&png(tag))).await.unwrap();
        first.get_or_insert(encoded);
    }
    assert!(!first.unwrap().path.exists());
    assert_eq!(vision.inner.lock().await.cache.len(), CACHE_LIMIT);
    vision.close().await;
}
