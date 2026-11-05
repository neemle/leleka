//! The image encoder client: the resident `strata-vision` process (llama.cpp mtmd plus the model's mmproj
//! file), its `ENC <image> <out>` line protocol, the content-hash cache, and the per-request embeddings file
//! (`serve/server.py` `Vision` and the image branch of `Service.prepare`).
//!
//! Everything format-level (SVE1 records, `<|image_pad|>` expansion, base64 wording, native formats) lives in
//! `leleka_serving_policy::vision`; this module owns the process and the files.
//!
//! Differences from the Python server, all deliberate:
//! * images in formats `stb_image` cannot read (WebP, TIFF, AVIF, ...) are refused with a clear message: Python
//!   converts them with Pillow, which a Python-free serving path does not have;
//! * a fetched `http(s)` image is capped at [`MAX_IMAGE_BYTES`], and a network failure is a 400 naming it;
//! * the per-request `req-*.sve` file is removed when the request ends (Python leaves it behind);
//! * the encoder's stderr is inherited, not discarded.

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use leleka_serving_policy::vision as policy;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex,
    time::timeout,
};

/// Encoded images kept on disk, oldest evicted first (`len(self.cache) > 64`).
pub const CACHE_LIMIT: usize = 64;
/// A fetched image larger than this is refused (Python reads without a limit).
pub const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
const FETCH_TIMEOUT: Duration = Duration::from_secs(60);
const START_TIMEOUT: Duration = Duration::from_secs(600);

/// The config's `vision` section.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    /// The `strata-vision` executable.
    pub exe: PathBuf,
    pub mmproj: PathBuf,
    /// The text model's first GGUF split (opened vocab-only for the tokenizer).
    pub model: PathBuf,
    #[serde(default)]
    pub gpu: bool,
    pub threads: Option<u32>,
    pub max_tokens: Option<u32>,
    /// Run the encoder on this card alone (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES`), so a spare GPU can
    /// hold it while the engine keeps the VRAM of its own cards.
    pub cuda_device: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionError {
    /// The caller's image is the problem: HTTP 400 (`ValueError` in Python).
    Invalid(String),
    /// The encoder itself failed (the pipe is gone, the process would not start).
    Failed(String),
}

/// One encoded image: its SVE1 file and the number of image tokens it stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    pub path: PathBuf,
    pub tokens: usize,
}

/// Keeps a request's temporary files alive until the last clone of the request is dropped.
#[derive(Clone, Debug, Default)]
pub struct Keep(Option<Arc<TempFile>>);

#[derive(Debug)]
struct TempFile(PathBuf);

struct Proc {
    child: Child,
    stdin: ChildStdin,
    lines: tokio::io::Lines<BufReader<ChildStdout>>,
}

#[derive(Default)]
struct Inner {
    proc: Option<Proc>,
    /// Content hash (first 32 hex of SHA-256 of the normalized bytes) -> encoded file; insertion order.
    cache: VecDeque<(String, Encoded)>,
}

pub struct Vision {
    config: VisionConfig,
    dir: PathBuf,
    inner: Mutex<Inner>,
    stopped: AtomicBool,
    serial: AtomicU64,
    /// Taken for the length of an encode and for every engine generation: the engine and the encoder (two processes)
    /// must not use the GPU at the same time. Python does the same with its request FIFO.
    pub gate: Arc<Mutex<()>>,
}

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

#[cfg(all(test, unix))]
mod tests {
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

    #[test]
    fn arguments_and_environment_follow_the_python_server() {
        let mut config = VisionConfig {
            exe: "/bin/strata-vision".into(),
            mmproj: "/m/p.gguf".into(),
            model: "/m/t.gguf".into(),
            gpu: true,
            threads: Some(6),
            max_tokens: Some(1024),
            cuda_device: Some(2),
        };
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
        assert_eq!(
            config.env(),
            vec![
                ("CUDA_DEVICE_ORDER", "PCI_BUS_ID".to_owned()),
                ("CUDA_VISIBLE_DEVICES", "2".to_owned())
            ]
        );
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

    #[tokio::test]
    async fn http_images_are_fetched_with_the_strata_agent() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/pic.png", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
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
        });
        assert_eq!(Vision::load(&url).await.unwrap(), png(9));
        assert!(
            matches!(Vision::load(&url).await, Err(VisionError::Invalid(m)) if m.contains("404"))
        );
        assert!(server.await.unwrap().iter().all(|a| a.ends_with("strata")));
    }

    #[tokio::test]
    async fn encoding_caches_by_content_and_combines_in_prompt_order() {
        let dir = scratch("encode");
        let vision = Vision::start(fake(&dir, "ok")).await.unwrap();
        assert!(vision.alive().await);
        let a = vision.encode(&data_url(&png(1))).await.unwrap();
        let b = vision.encode(&data_url(&png(2))).await.unwrap();
        let again = vision.encode(&data_url(&png(1))).await.unwrap();
        assert_eq!((a.tokens, b.tokens), (6, 6));
        assert_eq!(a, again, "the same picture is encoded once");
        assert_ne!(a.path, b.path);
        let log = std::fs::read_to_string(dir.join("enc.log")).unwrap();
        assert_eq!(log.lines().count(), 2);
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
}

mod impl_visionconfig;
#[allow(unused_imports)]
pub use impl_visionconfig::*;
mod impl_vision;
#[allow(unused_imports)]
pub use impl_vision::*;
mod impl_drop_for_vision;
#[allow(unused_imports)]
pub use impl_drop_for_vision::*;
