//! Moved out of the parent module by STRA-338: impl Drop_for_Vision, fn fetch.

#[allow(unused_imports)]
use super::*;

impl Drop for Vision {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

pub(super) async fn fetch(url: &str) -> Result<Vec<u8>, VisionError> {
    let fail = |e: &dyn std::fmt::Display| {
        VisionError::Invalid(format!("the image could not be fetched ({e})"))
    };
    let roots = webpki_root_certs::TLS_SERVER_ROOT_CERTS
        .iter()
        .map(|der| reqwest::Certificate::from_der(der.as_ref()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| fail(&e))?;
    let client = reqwest::Client::builder()
        .tls_certs_only(roots)
        .timeout(FETCH_TIMEOUT)
        .user_agent("strata")
        .build()
        .map_err(|e| fail(&e))?;
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(|e| fail(&e))?
        .error_for_status()
        .map_err(|e| fail(&e))?;
    let mut data = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| fail(&e))? {
        data.extend_from_slice(&chunk);
        if data.len() > MAX_IMAGE_BYTES {
            return Err(VisionError::Invalid(format!(
                "the image is larger than {} MiB",
                MAX_IMAGE_BYTES >> 20
            )));
        }
    }
    Ok(data)
}
