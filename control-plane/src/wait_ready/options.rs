//! The flags of `wait-ready`: a loopback origin, the model ID, an optional key file and the wait budget.
use std::{collections::BTreeMap, net::IpAddr, time::Duration};

use reqwest::Url;

const USAGE: &str = concat!(
    "usage: strata-next wait-ready --url LOOPBACK_ORIGIN --model ID ",
    "[--key-file FILE] [--timeout-s N]"
);
const NOT_LOOPBACK: &str = concat!(
    "readiness URL must be an HTTP literal loopback origin without credentials, path, query or fragment; ",
    "use an SSH tunnel for remote nodes"
);

pub(super) struct Options {
    pub(super) url: Url,
    pub(super) model: String,
    pub(super) key_file: Option<String>,
    pub(super) timeout: Duration,
}

type Flags<'a> = BTreeMap<&'a str, &'a String>;

pub(super) fn parse(args: &[String]) -> Result<Options, String> {
    let values = flag_values(args)?;
    let url = loopback_status_url(&values)?;
    let model = model_id(&values)?;
    let seconds = timeout_seconds(&values)?;
    Ok(Options {
        url,
        model,
        timeout: Duration::from_secs(seconds),
        key_file: values.get("--key-file").map(|s| s.to_string()),
    })
}

fn flag_values(args: &[String]) -> Result<Flags<'_>, String> {
    let mut values = BTreeMap::new();
    let mut args = args.iter();
    while let Some(flag) = args.next() {
        if !matches!(
            flag.as_str(),
            "--url" | "--model" | "--key-file" | "--timeout-s"
        ) {
            return Err(USAGE.into());
        }
        let value = args.next().ok_or(USAGE)?;
        if values.insert(flag.as_str(), value).is_some() {
            return Err(USAGE.into());
        }
    }
    Ok(values)
}

fn is_loopback_host(url: &Url) -> bool {
    url.host_str()
        .and_then(|host| {
            host.trim_start_matches('[')
                .trim_end_matches(']')
                .parse::<IpAddr>()
                .ok()
        })
        .is_some_and(|ip| ip.is_loopback())
}

fn is_plain_loopback_root(url: &Url) -> bool {
    url.scheme() == "http"
        && is_loopback_host(url)
        && url.username().is_empty()
        && url.password().is_none()
        && url.path() == "/"
        && url.query().is_none()
        && url.fragment().is_none()
        && !url.port_or_known_default().is_none_or(|port| port == 0)
}

fn loopback_status_url(values: &Flags<'_>) -> Result<Url, String> {
    let mut url =
        Url::parse(values.get("--url").ok_or(USAGE)?).map_err(|_| "invalid readiness URL")?;
    if !is_plain_loopback_root(&url) {
        return Err(NOT_LOOPBACK.into());
    }
    url.set_path("/status");
    Ok(url)
}

fn model_id(values: &Flags<'_>) -> Result<String, String> {
    let model = values.get("--model").ok_or(USAGE)?.to_string();
    if model.trim().is_empty() || model.len() > 4096 || model.chars().any(char::is_control) {
        return Err("model ID must contain 1..4096 bytes without control characters".into());
    }
    Ok(model)
}

fn timeout_seconds(values: &Flags<'_>) -> Result<u64, String> {
    let seconds = match values.get("--timeout-s") {
        Some(value) => value
            .parse::<u64>()
            .map_err(|_| "timeout-s must be 1..3600")?,
        None => 300,
    };
    if !(1..=3600).contains(&seconds) {
        return Err("timeout-s must be 1..3600".into());
    }
    Ok(seconds)
}
