//! UTC timestamps without a date library (days-from-civil, Howard Hinnant), and the monotonic [`Clock`] port.
use std::time::{SystemTime, UNIX_EPOCH};

mod clock;
pub use clock::{AnyClock, Clock, ManualClock, Stopwatch, SystemClock};

/// Milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// `2026-11-02T10:11:12.345Z`.
pub fn format_utc_ms(ms: u64) -> String {
    let secs = ms / 1000;
    let (y, m, d) = civil_from_days(i64::try_from(secs / 86_400).unwrap_or(i64::MAX / 2));
    let rem = secs % 86_400;
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{:03}Z", rem / 3600, rem % 3600 / 60, rem % 60, ms % 1000)
}

/// The `-`, `T` and `:` of `2026-11-02T10:11:12` sit where they should.
fn has_separators(b: &[u8]) -> bool {
    [(4, b'-'), (7, b'-'), (10, b'T'), (13, b':'), (16, b':')].iter().all(|&(at, c)| b[at] == c)
}

/// Month, day, hour, minute and second are in their calendar ranges (a leap second is accepted).
fn in_calendar_range(mo: u64, d: u64, h: u64, mi: u64, s: u64) -> bool {
    (1..=12).contains(&mo) && (1..=31).contains(&d) && h <= 23 && mi <= 59 && s <= 60
}

/// The milliseconds of an optional `.fff` fraction, and the text that follows it.
fn fraction_ms(rest: &str) -> Option<(u64, &str)> {
    let Some(fraction) = rest.strip_prefix('.') else {
        return Some((0, rest));
    };
    let digits: String = fraction.chars().take_while(char::is_ascii_digit).take(3).collect();
    if digits.is_empty() {
        return None;
    }
    let ms = digits.parse::<u64>().ok()? * 10u64.pow(3 - digits.len() as u32);
    Some((ms, fraction.trim_start_matches(|c: char| c.is_ascii_digit())))
}

/// The numbers of `YYYY-MM-DDThh:mm:ss`: ([year, month, day], [hour, minute, second]).
fn date_time_fields(text: &str) -> Option<([u64; 3], [u64; 3])> {
    let num = |from: usize, to: usize| -> Option<u64> { text.get(from..to)?.parse::<u64>().ok() };
    let date = [num(0, 4)?, num(5, 7)?, num(8, 10)?];
    let time = [num(11, 13)?, num(14, 16)?, num(17, 19)?];
    Some((date, time))
}

/// The inverse of [`format_utc_ms`]; also accepts the form without milliseconds (`...:12Z`).
pub fn parse_utc_ms(text: &str) -> Option<u64> {
    let b = text.as_bytes();
    if b.len() < 20 || !has_separators(b) {
        return None;
    }
    let ([y, mo, d], [h, mi, s]) = date_time_fields(text)?;
    if !in_calendar_range(mo, d, h, mi, s) {
        return None;
    }
    let (ms, rest) = fraction_ms(&text[19..])?;
    if rest != "Z" {
        return None;
    }
    let days = days_from_civil(y as i64, mo as u32, d as u32);
    let secs = u64::try_from(days).ok()? * 86_400 + h * 3600 + mi * 60 + s;
    Some(secs * 1000 + ms)
}

/// `90s`, `15m`, `2h`, `7d` as milliseconds (a bare number is seconds).
pub fn parse_duration_ms(text: &str) -> Option<u64> {
    let text = text.trim();
    let (digits, unit) = text.split_at(text.find(|c: char| !c.is_ascii_digit()).unwrap_or(text.len()));
    let n: u64 = digits.parse().ok()?;
    let scale = match unit {
        "" | "s" => 1000,
        "ms" => 1,
        "m" => 60_000,
        "h" => 3_600_000,
        "d" => 86_400_000,
        _ => return None,
    };
    n.checked_mul(scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_and_parses_known_instants() {
        assert_eq!(format_utc_ms(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(format_utc_ms(1_793_613_072_345), "2026-11-02T09:51:12.345Z");
        assert_eq!(format_utc_ms(951_782_400_000), "2000-02-29T00:00:00.000Z");
        for ms in [0, 1, 999, 1_793_613_072_345, 4_102_444_799_999] {
            assert_eq!(parse_utc_ms(&format_utc_ms(ms)), Some(ms), "{ms}");
        }
        assert_eq!(parse_utc_ms("2026-11-02T09:51:12Z"), Some(1_793_613_072_000));
        assert_eq!(parse_utc_ms("2026-11-02 09:51:12Z"), None);
        assert_eq!(parse_utc_ms("garbage"), None);
    }

    #[test]
    fn durations_have_units() {
        assert_eq!(parse_duration_ms("90"), Some(90_000));
        assert_eq!(parse_duration_ms("15m"), Some(900_000));
        assert_eq!(parse_duration_ms("2h"), Some(7_200_000));
        assert_eq!(parse_duration_ms("1d"), Some(86_400_000));
        assert_eq!(parse_duration_ms("5x"), None);
        assert_eq!(parse_duration_ms(""), None);
    }
}
