"""Run the Codex CLI with a prompt passed byte for byte (trailing newline included), as hrms_driver.py does (STRA-414 tooling)."""
import subprocess
import sys

codex, events, err, prompt_file = sys.argv[1:5]
extra = sys.argv[5:]
text = open(prompt_file, newline="").read()
with open(events, "w") as out, open(err, "w") as e:
    rc = subprocess.run([codex, "exec", *extra, "--json", "--skip-git-repo-check", text] if "resume" not in extra else
                        [codex, "exec", "resume", "--last", "--json", "--skip-git-repo-check", text],
                        stdin=subprocess.DEVNULL, stdout=out, stderr=e, timeout=240).returncode
print("rc", rc)
