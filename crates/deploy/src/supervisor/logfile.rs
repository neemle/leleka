//! The supervisor's own log file: UTC time stamps, rotation and private (mode 0600) appends.

use super::{File, LOG_ROTATE_BYTES, Log, Path, PathBuf, SystemTime, UNIX_EPOCH, Write};

/// Seconds since the epoch.
pub(super) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `YYYY-MM-DDTHH:MM:SSZ` without a date library (days-from-civil, Howard Hinnant).
pub fn format_utc(unix: u64) -> String {
    let days = (unix / 86_400) as i64;
    let secs = unix % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { year + 1 } else { year };
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs % 3600 / 60,
        secs % 60
    )
}

/// Move a log that grew past the limit to `NAME.1` (one generation is kept).
pub fn rotate_log(path: &Path, limit: u64) -> std::io::Result<bool> {
    match std::fs::metadata(path) {
        Ok(meta) if meta.len() > limit => {
            let mut old = path.as_os_str().to_owned();
            old.push(".1");
            std::fs::rename(path, PathBuf::from(old))?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(super) fn open_log(path: &Path) -> std::io::Result<File> {
    rotate_log(path, LOG_ROTATE_BYTES)?;
    private_append(path)
}

pub(super) fn private_append(path: &Path) -> std::io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

/// Write `contents` atomically with mode 0600.
pub fn write_private(path: &Path, contents: &str) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp{}", std::process::id()));
    let tmp = PathBuf::from(tmp);
    {
        let mut options = std::fs::OpenOptions::new();
        options.create(true).truncate(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp)?;
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
    }
    std::fs::rename(tmp, path)
}
impl Log {
    /// The log of a supervisor that writes to `file`.
    pub(super) fn new(file: File) -> Self {
        Log {
            file: std::sync::Mutex::new(file),
        }
    }

    /// A free-text note of the supervisor (the text is the message of a `msg` event).
    pub(super) fn line(&self, message: &str) {
        self.event(leleka_obs::Level::Info, "msg", &[("msg", message.into())]);
    }

    /// One structured event: JSON in `leleka.log`, and on standard error (the journal, or the terminal as key=value
    /// text). Lifecycle events are rare by nature, so they are not sampled.
    pub(super) fn event(
        &self,
        level: leleka_obs::Level,
        ev: &str,
        fields: &[leleka_obs::Field<'_>],
    ) {
        let now = leleka_obs::now_ms();
        let head = leleka_obs::EventHead { ts_ms: now, level, comp: "supervisor", ev };
        let file_line = leleka_obs::format_line(&file_settings(), head, fields, 0) + "\n";
        if level >= leleka_obs::settings().min_level {
            let shown = leleka_obs::format_line(leleka_obs::settings(), head, fields, 0) + "\n";
            let _ = std::io::stderr().write_all(shown.as_bytes());
        }
        if let Ok(mut file) = self.file.lock() {
            let _ = file.write_all(file_line.as_bytes());
        }
    }
}

/// The format of `leleka.log`: JSON lines, every level.
fn file_settings() -> leleka_obs::Settings {
    leleka_obs::Settings {
        min_level: leleka_obs::Level::Debug,
        format: leleka_obs::Format::Json,
        debug: false,
        legacy: false,
    }
}
