//! Entry point of `service-switch`: sends `reconcile` to the reconcile command and every other call to the switch
//! transaction; holds the argument parsing of `reconcile`.

use super::{BTreeMap, Value, arguments, reconcile};
#[cfg(unix)]
use super::transaction;

pub async fn run(args: &[String]) -> Result<Value, String> {
    if args.first().is_some_and(|arg| arg == "reconcile") {
        return reconcile(&args[1..]).await;
    }
    let args = arguments(args)?;
    if !cfg!(target_os = "linux") {
        return Err("service-switch requires Linux systemd user services".into());
    }
    #[cfg(unix)]
    {
        transaction::switch(&args).await
    }
    #[cfg(not(unix))]
    Err("service-switch requires Linux".into())
}

pub(super) fn reconcile_arguments(args: &[String]) -> Result<BTreeMap<String, String>, String> {
    const HELP: &str = "usage: service-switch reconcile --catalog FILE --state-dir DIR --expected-journal-sha SHA256";
    let mut result = BTreeMap::new();
    let (pairs, remainder) = args.as_chunks::<2>();
    if !remainder.is_empty() {
        return Err(HELP.into());
    }
    for [flag, value] in pairs {
        if !matches!(
            flag.as_str(),
            "--catalog" | "--state-dir" | "--expected-journal-sha"
        ) || result.insert(flag.clone(), value.clone()).is_some()
        {
            return Err(HELP.into());
        }
    }
    if result.len() != 3 {
        return Err(HELP.into());
    }
    let sha = &result["--expected-journal-sha"];
    if sha.len() != 64
        || !sha
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err("expected journal SHA must be 64 lowercase hex digits".into());
    }
    Ok(result)
}
