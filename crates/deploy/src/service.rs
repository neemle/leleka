//! `leleka service install|uninstall|status|start|stop`: keep the service running without a terminal.
//!
//! * Native route (Windows): a Task Scheduler task that runs `leleka.exe run --config ... --hidden` at logon of the
//!   installing user and restarts it when it fails. The task XML is generated here (pure text, unit-tested) and handed
//!   to `schtasks.exe`.
//! * WSL route: the Linux user unit that `leleka up` installed is enabled/started inside the distribution, and a second
//!   task (`leleka.exe service hold`) keeps the WSL2 VM alive after logon, because WSL2 shuts the VM down when no
//!   `wsl.exe` process remains and a systemd user unit dies with it.
//!
//! Nothing here registers a task unless the operator runs `service install`; the unit tests only look at generated
//! text.

/// Name of the task of the native service.
pub const NATIVE_TASK: &str = "Leleka";
/// Name of the task that holds the WSL2 VM open.
pub const WSL_TASK: &str = "Leleka-WSL";
/// The systemd user unit written by `leleka up` inside the distribution.
pub const WSL_UNIT: &str = "leleka.service";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TaskSpec {
    /// Task name (also its URI `\NAME`).
    pub name: String,
    pub description: String,
    /// The program, an absolute path.
    pub command: String,
    /// Its command line (already quoted for `CreateProcess`).
    pub arguments: String,
    pub working_dir: String,
    /// `DOMAIN\user` of the account the task runs as (the one installing it).
    pub user: String,
    /// Delay after logon in seconds, so that the desktop session and the GPU driver are up.
    pub logon_delay_s: u32,
}

pub fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Quote one argument for a Windows command line (`CommandLineToArgvW` rules, enough for paths).
pub fn quote_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        return arg.to_owned();
    }
    let mut out = String::from("\"");
    let mut backslashes = 0;
    for c in arg.chars() {
        match c {
            '\\' => backslashes += 1,
            '"' => {
                out.push_str(&"\\".repeat(backslashes * 2 + 1));
                out.push('"');
                backslashes = 0;
            }
            c => {
                out.push_str(&"\\".repeat(backslashes));
                backslashes = 0;
                out.push(c);
            }
        }
    }
    out.push_str(&"\\".repeat(backslashes * 2));
    out.push('"');
    out
}

/// The text of the task definition; the `{name}` holes are filled by [`task_xml`].
macro_rules! task_xml_template {
    () => {
        r#"<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.4" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>{description}</Description>
    <URI>\{name}</URI>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>{user}</UserId>
      <Delay>PT{delay}S</Delay>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{user}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>6</Priority>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>3</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{command}</Command>
      <Arguments>{arguments}</Arguments>
      <WorkingDirectory>{working_dir}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"#
    };
}

/// The Task Scheduler XML (schema 1.4): at logon of `user`, interactive token, least privilege, no time limit,
/// restart up to
/// three times a minute apart when it fails, one instance only, battery and idle do not matter.
pub fn task_xml(spec: &TaskSpec) -> String {
    let e = xml_escape;
    format!(
        task_xml_template!(),
        description = e(&spec.description),
        name = e(&spec.name),
        user = e(&spec.user),
        delay = spec.logon_delay_s,
        command = e(&spec.command),
        arguments = e(&spec.arguments),
        working_dir = e(&spec.working_dir),
    )
}

/// `schtasks /Create /XML` wants UTF-16LE with a byte-order mark when the declaration says UTF-16.
pub fn utf16le_with_bom(text: &str) -> Vec<u8> {
    let mut bytes = vec![0xff, 0xfe];
    for unit in text.encode_utf16() {
        bytes.extend(unit.to_le_bytes());
    }
    bytes
}

/// The directory part of a Windows path, whatever OS this runs on (`std::path` only knows its own separator).
fn parent_dir(path: &str) -> String {
    path.rfind(['\\', '/'])
        .map(|i| path[..i].to_owned())
        .unwrap_or_default()
}

/// The task that runs the native supervisor: `leleka.exe run --config CONFIG --hidden`.
pub fn native_task(leleka_exe: &str, config: &str, user: &str) -> TaskSpec {
    TaskSpec {
        name: NATIVE_TASK.into(),
        description: "Leleka runtime (engine, gateway, API) started at logon; stop it with `leleka service stop` or \
            `leleka down`".into(),
        command: leleka_exe.into(),
        arguments: format!("run --config {} --hidden", quote_arg(config)),
        working_dir: parent_dir(leleka_exe),
        user: user.into(),
        logon_delay_s: 30,
    }
}

/// The task that keeps the WSL2 VM alive and starts the user unit: `leleka.exe service hold --wsl-distro NAME
/// --hidden`.
pub fn wsl_task(leleka_exe: &str, distro: &str, user: &str) -> TaskSpec {
    TaskSpec {
        name: WSL_TASK.into(),
        description: "Starts the Leleka user unit in WSL2 and keeps the WSL2 VM running (WSL2 stops its VM when no \
            wsl.exe process is left)".into(),
        command: leleka_exe.into(),
        arguments: format!("service hold --wsl-distro {} --hidden", quote_arg(distro)),
        working_dir: parent_dir(leleka_exe),
        user: user.into(),
        logon_delay_s: 30,
    }
}

/// What `schtasks /Query /TN NAME /FO LIST /V` says, reduced to the fields `service status` prints.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TaskState {
    pub status: Option<String>,
    pub last_run: Option<String>,
    pub last_result: Option<String>,
    pub next_run: Option<String>,
}

pub fn parse_schtasks_query(text: &str) -> TaskState {
    let mut state = TaskState::default();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim().to_owned();
        match key.trim() {
            "Status" => state.status = Some(value),
            "Last Run Time" => state.last_run = Some(value),
            "Last Result" => state.last_result = Some(value),
            "Next Run Time" => state.next_run = Some(value),
            _ => {}
        }
    }
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> TaskSpec {
        native_task(
            r"C:\Users\pavel\AppData\Local\leleka\bin\leleka.exe",
            r"C:\Users\pavel\AppData\Local\leleka\state\leleka.json",
            r"LAPTOP\pavel",
        )
    }

    /// Every opened tag is closed in order (the XML has no attributes with `>` and no CDATA).
    fn balanced(xml: &str) -> bool {
        let mut stack: Vec<String> = Vec::new();
        let mut rest = xml;
        while let Some(start) = rest.find('<') {
            let Some(end) = rest[start..].find('>') else {
                return false;
            };
            let tag = &rest[start + 1..start + end];
            rest = &rest[start + end + 1..];
            if tag.starts_with('?') || tag.ends_with('/') {
                continue;
            }
            if let Some(name) = tag.strip_prefix('/') {
                if stack.pop().as_deref() != Some(name) {
                    return false;
                }
            } else {
                stack.push(tag.split_whitespace().next().unwrap_or("").to_owned());
            }
        }
        stack.is_empty()
    }

    #[test]
    fn the_task_runs_at_logon_hidden_and_restarts_on_failure() {
        let xml = task_xml(&spec());
        assert!(balanced(&xml), "{xml}");
        for needle in [
            r#"encoding="UTF-16""#,
            r"<URI>\Leleka</URI>",
            "<LogonTrigger>",
            r"<UserId>LAPTOP\pavel</UserId>",
            "<LogonType>InteractiveToken</LogonType>",
            "<RunLevel>LeastPrivilege</RunLevel>",
            "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>",
            "<RestartOnFailure>",
            "<Interval>PT1M</Interval>",
            "<Count>3</Count>",
            "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>",
            "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>",
            r"<Command>C:\Users\pavel\AppData\Local\leleka\bin\leleka.exe</Command>",
            r"<Arguments>run --config C:\Users\pavel\AppData\Local\leleka\state\leleka.json --hidden</Arguments>",
            r"<WorkingDirectory>C:\Users\pavel\AppData\Local\leleka\bin</WorkingDirectory>",
        ] {
            assert!(xml.contains(needle), "{needle}\n{xml}");
        }
        // No secret and no password can be in it: it only names a program, a path and an account.
        assert!(!xml.to_ascii_lowercase().contains("password"));
    }

    #[test]
    fn paths_with_spaces_and_markup_characters_stay_valid_xml() {
        let task = native_task(
            r"C:\Program Files\Le & Le\leleka.exe",
            r"D:\my state\leleka.json",
            r"PC\o'neil <x>",
        );
        let xml = task_xml(&task);
        assert!(balanced(&xml), "{xml}");
        assert!(xml.contains("<Command>C:\\Program Files\\Le &amp; Le\\leleka.exe</Command>"));
        assert!(
            xml.contains(r#"<Arguments>run --config &quot;D:\my state\leleka.json&quot; --hidden</Arguments>"#),
            "{xml}"
        );
        assert!(xml.contains(r"<UserId>PC\o&apos;neil &lt;x&gt;</UserId>"));
    }

    #[test]
    fn argument_quoting_follows_the_windows_rules() {
        assert_eq!(quote_arg("plain"), "plain");
        assert_eq!(quote_arg(r"C:\a b\c"), r#""C:\a b\c""#);
        assert_eq!(quote_arg(r"C:\a b\"), r#""C:\a b\\""#);
        assert_eq!(quote_arg(r#"say "hi""#), r#""say \"hi\"""#);
        assert_eq!(quote_arg(""), "\"\"");
    }

    #[test]
    fn the_wsl_task_holds_the_vm_through_the_front_end() {
        let task = wsl_task(r"C:\tools\leleka.exe", "Ubuntu", r"LAPTOP\pavel");
        assert_eq!(task.name, "Leleka-WSL");
        assert_eq!(task.arguments, "service hold --wsl-distro Ubuntu --hidden");
        assert!(balanced(&task_xml(&task)));
    }

    #[test]
    fn the_file_is_utf16_with_a_bom() {
        let bytes = utf16le_with_bom("<a>é</a>");
        assert_eq!(&bytes[..2], &[0xff, 0xfe]);
        assert_eq!(bytes.len(), 2 + 2 * "<a>é</a>".chars().count());
    }

    #[test]
    fn schtasks_output_is_reduced_to_the_state() {
        let state = parse_schtasks_query(
            "Folder: \\\nHostName:                             LAPTOP\nTaskName:                             \
            \\Leleka\nNext Run Time:                        N/A\nStatus:                               Running\nLast \
            Run Time:                        10/25/2026 2:00:00 PM\nLast Result:                          267009\n",
        );
        assert_eq!(state.status.as_deref(), Some("Running"));
        assert_eq!(state.last_result.as_deref(), Some("267009"));
        assert_eq!(state.next_run.as_deref(), Some("N/A"));
        assert!(state.last_run.unwrap().starts_with("10/25/2026"));
    }
}
