//! Model manifest handling: verify, fetch with retry, the HTTP client and the Hugging Face request rules.

use super::{
    ACCEPT_ENCODING, Client, Component, Duration, Error, FETCH_ATTEMPTS, Manifest, ModelFile, Path, RANGE,
    RequestBuilder, Result, StatusCode, fetch_one, fs, io, preflight_space, verify_one,
};

impl Manifest {
    pub async fn load(path: &Path) -> Result<Self> {
        Self::parse(&fs::read(path).await?)
    }

    pub async fn from_spec(spec: &str) -> Result<Self> {
        if spec == "qwen-iq3-s" {
            Self::parse(include_bytes!(
                "../../../manifests/qwen3.8-flash-next-iq3-s.json"
            ))
        } else {
            Self::load(Path::new(spec)).await
        }
    }

    pub(super) fn parse(bytes: &[u8]) -> Result<Self> {
        let manifest: Self = serde_json::from_slice(bytes)?;
        if manifest.schema_version != 1 || manifest.files.is_empty() {
            return Err("model manifest needs schema_version 1 and at least one file".into());
        }
        let mut names = std::collections::HashSet::new();
        for file in &manifest.files {
            check_entry(file, &mut names)?;
            check_url(file)?;
        }
        Ok(manifest)
    }
}

/// One manifest entry: a plain unique file name, a non-zero size and a hex SHA-256.
fn check_entry<'a>(
    file: &'a ModelFile,
    names: &mut std::collections::HashSet<&'a String>,
) -> Result<()> {
    let path = Path::new(&file.name);
    if path.components().count() != 1
        || !matches!(path.components().next(), Some(Component::Normal(_)))
        || !names.insert(&file.name)
        || file.size == 0
        || file.sha256.len() != 64
        || !file.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(format!("invalid model file entry: {}", file.name).into());
    }
    Ok(())
}

/// One manifest URL: HTTPS (or loopback HTTP) without credentials.
fn check_url(file: &ModelFile) -> Result<()> {
    let url = reqwest::Url::parse(&file.url)?;
    if url.scheme() != "https"
        && !(url.scheme() == "http" && matches!(url.host_str(), Some("127.0.0.1" | "localhost")))
    {
        return Err(format!("model URL must use HTTPS: {}", file.name).into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(format!("model URL must not contain credentials: {}", file.name).into());
    }
    Ok(())
}

pub async fn verify(manifest: &Manifest, output: &Path) -> Result<()> {
    for file in &manifest.files {
        let path = output.join(&file.name);
        verify_one(file, &path).await?;
        crate::elog!("verified {}", path.display());
    }
    Ok(())
}

/// The HTTP client every acquisition path uses: HTTPS with the bundled root set, loopback HTTP for local mirrors and
/// tests, no redirects to other schemes or with credentials.
pub(crate) fn http_client() -> Result<Client> {
    // A scratch image and a standalone musl binary may have no host CA store.
    // Keep certificate and hostname verification, with a root set in the binary.
    let roots = webpki_root_certs::TLS_SERVER_ROOT_CERTS
        .iter()
        .map(|der| reqwest::Certificate::from_der(der.as_ref()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(Client::builder()
        .tls_certs_only(roots)
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(120))
        .redirect(reqwest::redirect::Policy::custom(|attempt| {
            let url = attempt.url();
            if attempt.previous().len() >= 10 {
                attempt.error("too many redirects")
            } else if url.scheme() == "https"
                || (url.scheme() == "http"
                    && matches!(url.host_str(), Some("127.0.0.1" | "localhost")))
            {
                if url.username().is_empty() && url.password().is_none() {
                    attempt.follow()
                } else {
                    attempt.error("refusing a model redirect containing credentials")
                }
            } else {
                attempt.error("refusing a non-HTTPS model redirect")
            }
        }))
        .build()?)
}

/// The `HF_TOKEN` environment variable: unset or empty is no token; whitespace or non-UTF-8 is an error.
fn hub_token_from_env() -> Result<Option<String>> {
    match std::env::var("HF_TOKEN") {
        Ok(token) if token.is_empty() => Ok(None),
        Ok(token) if token.chars().any(char::is_whitespace) => {
            Err("HF_TOKEN must not contain whitespace".into())
        }
        Ok(token) => Ok(Some(token)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err("HF_TOKEN must contain valid UTF-8".into()),
    }
}

pub async fn fetch(manifest: &Manifest, output: &Path) -> Result<()> {
    fs::create_dir_all(output).await?;
    preflight_space(manifest, output).await?;
    let client = http_client()?;
    let hub_token = hub_token_from_env()?;
    for file in &manifest.files {
        fetch_one_with_retry(&client, file, output, hub_token.as_deref()).await?;
    }
    Ok(())
}

pub(super) async fn fetch_one_with_retry(
    client: &Client,
    file: &ModelFile,
    output: &Path,
    hub_token: Option<&str>,
) -> Result<()> {
    for attempt in 1..=FETCH_ATTEMPTS {
        match fetch_one(client, file, output, hub_token).await {
            Ok(()) => return Ok(()),
            Err(error) if attempt < FETCH_ATTEMPTS && retryable_fetch_error(error.as_ref()) => {
                let delay = Duration::from_secs(1 << (attempt - 1));
                crate::elog!(
                    "temporary download failure for {} (attempt {attempt}/{FETCH_ATTEMPTS}): {error}; retrying in {}s",
                    file.name,
                    delay.as_secs()
                );
                tokio::time::sleep(delay).await;
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!("the final fetch attempt returns directly")
}

pub(super) fn retryable_fetch_error(error: &(dyn Error + 'static)) -> bool {
    if let Some(network) = error.downcast_ref::<reqwest::Error>() {
        return network.is_connect()
            || network.is_timeout()
            || network.is_body()
            || network.status().is_some_and(|status| {
                status.is_server_error()
                    || status == StatusCode::TOO_MANY_REQUESTS
                    || status == StatusCode::REQUEST_TIMEOUT
            });
    }
    error
        .downcast_ref::<io::Error>()
        .is_some_and(|local| local.kind() == io::ErrorKind::UnexpectedEof)
}

pub(super) fn model_request(
    client: &Client,
    file: &ModelFile,
    offset: u64,
    hub_token: Option<&str>,
) -> Result<RequestBuilder> {
    let url = reqwest::Url::parse(&file.url)?;
    let mut request = client.get(url.clone()).header(ACCEPT_ENCODING, "identity");
    if is_hugging_face_url(&url)
        && let Some(token) = hub_token
    {
        request = request.bearer_auth(token);
    }
    if offset > 0 {
        request = request.header(RANGE, format!("bytes={offset}-"));
    }
    Ok(request)
}

pub(super) fn is_hugging_face_url(url: &reqwest::Url) -> bool {
    url.scheme() == "https" && url.host_str() == Some("huggingface.co")
}
