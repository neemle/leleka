//! The date line of the gpt-oss system message: how the config chooses it, and the civil date of a Unix time.

/// What the system message says about the date (`prompt_date` in the config, `LELEKA_PROMPT_DATE`).
///
/// The gpt-oss template writes `Current date: YYYY-MM-DD`, so the date is part of the prefix that a worker's cache
/// is matched on: with `Utc` (the default) every cache misses after it once a day, at midnight UTC. `Fixed` pins a
/// date, and `None` leaves the line out (experimental: the model is trained with it) for clients that give the date
/// as a tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptDate {
    Utc,
    None,
    Fixed(String),
}

/// `YYYY-MM-DD` (UTC) for a count of seconds since the Unix epoch.
pub fn civil_date(seconds: u64) -> String {
    // days since 1970-01-01 to a proleptic Gregorian date (Howard Hinnant's algorithm)
    let days = (seconds / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

impl PromptDate {
    /// `utc`, `none` or a date `YYYY-MM-DD`.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.trim() {
            "utc" => Ok(Self::Utc),
            "none" => Ok(Self::None),
            date => {
                let parts: Vec<&str> = date.split('-').collect();
                let number = |part: &str, digits: usize| {
                    (part.len() == digits && part.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| part.parse::<u32>().ok())
                        .flatten()
                };
                if let [year, month, day] = parts[..]
                    && let (Some(year), Some(month), Some(day)) =
                        (number(year, 4), number(month, 2), number(day, 2))
                    && (1..=12).contains(&month)
                    && (1..=days_in_month(year, month)).contains(&day)
                {
                    return Ok(Self::Fixed(date.to_owned()));
                }
                Err(format!(
                    "prompt_date must be utc, none or a date YYYY-MM-DD, not {text:?}"
                ))
            }
        }
    }
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        2 if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) => {
            29
        }
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}
