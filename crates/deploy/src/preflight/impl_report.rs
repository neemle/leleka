//! Moved out of the parent module by STRA-338: impl Report, fn gib, fn check, fn pass.

#[allow(unused_imports)]
use super::*;

impl Report {
    pub fn failed(&self) -> bool {
        self.checks.iter().any(|c| c.level == Level::Fail)
    }
    pub fn count(&self, level: Level) -> usize {
        self.checks.iter().filter(|c| c.level == level).count()
    }
    pub fn render(&self) -> String {
        let mut out = format!("preflight (profile {}):\n", self.profile);
        for check in &self.checks {
            let tag = match check.level {
                Level::Pass => "ok  ",
                Level::Warn => "WARN",
                Level::Fail => "FAIL",
            };
            out.push_str(&format!("  [{tag}] {}: {}\n", check.title, check.detail));
            if check.level != Level::Pass
                && let Some(fix) = &check.fix
            {
                for line in fix.lines() {
                    out.push_str(&format!("         fix: {line}\n"));
                }
            }
        }
        out.push_str(&format!(
            "  {} failed, {} warnings, {} ok\n",
            self.count(Level::Fail),
            self.count(Level::Warn),
            self.count(Level::Pass)
        ));
        out
    }
}

pub(super) fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

pub(super) fn check(
    id: &'static str,
    level: Level,
    title: &str,
    detail: String,
    fix: Option<String>,
) -> Check {
    Check {
        id,
        level,
        title: title.to_owned(),
        detail,
        fix,
    }
}

pub(super) fn pass(id: &'static str, title: &str, detail: String) -> Check {
    check(id, Level::Pass, title, detail, None)
}
