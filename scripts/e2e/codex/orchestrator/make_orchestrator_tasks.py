#!/usr/bin/env python3
"""Build the task root of the orchestrator sub-agent smoke job (TEST TOOLING, stdlib only).

    make_orchestrator_tasks.py SOURCE_TASKS_ROOT OUT_TASKS_ROOT

Copies smoke-mini (warm-up cell) and nestng-crm (single-agent control) from the frozen task root of the Codex comparison, and adds
`nestng-crm-orch`: the same seed, the same acceptance script, and a prompt that is the nestng-crm specification cut at the Backend and
Frontend sections (word for word) inside an orchestrator frame that tells the model to spawn two sub-agents. A fresh MANIFEST.sha256 is
written for the three tasks. The orchestrator prompt is derived from the control prompt, so the specification cannot drift.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "delta"))
import taskfile  # noqa: E402

ORCH_ID = "nestng-crm-orch"
FRAME_HEAD = (
    "You are the orchestrator of a small team of sub-agents. Your job is to get the work below done by delegating it to "
    "sub-agents and then integrating their results.\n\n"
)
PLAN = (
    "Plan for the team (follow it exactly):\n"
    "1. In your very first response call the spawn_agent tool twice, so that both sub-agents start at the same time: one backend "
    "worker for `backend/` and one frontend worker for `frontend/`. A sub-agent cannot see this conversation, so each message must "
    "contain the full specification of its part (copy the Backend or the Frontend section below word for word), tell it to work "
    "only inside its own directory, to run the commands that verify its part, and to reply with a short summary and the list of "
    "files it changed.\n"
    "2. Do not write the backend or the frontend yourself while the sub-agents work. Use wait_agent until both sub-agents have "
    "finished.\n"
    "3. Then write the short top-level README.md that says how to run everything and verify the result yourself: run `npm test`, "
    "`npm run test:e2e` and `npm run build` in `backend/`, `npm run build` in `frontend/`, start the server and exercise it with "
    "curl. If something fails, fix it yourself with small edits. Do not spawn any other sub-agents.\n\n"
)
CLOSING = "When all of this works, reply with a short summary of what was built and how it was verified."


def split_control_prompt(prompt):
    """-> (intro, backend_section, frontend_section) of the nestng-crm prompt; fails loudly when the layout changes."""
    i_back, i_front, i_work = prompt.index("\nBackend ("), prompt.index("\nFrontend ("), prompt.index("\nWork step by step")
    if not 0 < i_back < i_front < i_work:
        raise ValueError("unexpected section order in the nestng-crm prompt")
    return prompt[:i_back].strip("\n"), prompt[i_back:i_front].strip("\n"), prompt[i_front:i_work].strip("\n")


def orchestrator_prompt(control_prompt):
    intro, backend, frontend = split_control_prompt(control_prompt)
    return FRAME_HEAD + intro + "\n\n" + PLAN + backend + "\n\n" + frontend + "\n\n" + CLOSING


def orchestrator_task_md(control_md, control_prompt):
    head, rest = control_md.split("## Prompt", 1)
    head = head.replace("id: nestng-crm\n", "id: %s\n" % ORCH_ID).replace("title: Simple NestJS + Angular CRM", "title: Simple NestJS + Angular CRM, orchestrator with two sub-agents")
    ext = rest.split("<!-- PROMPT END -->", 1)[1]
    note = "\nOrchestrator variant of nestng-crm (spec node experiments/orchestrator-subagents-smoke.md): same seed and acceptance, prompt built by make_orchestrator_tasks.py.\n\n"
    return head.rstrip("\n") + "\n" + note + "## Prompt\n<!-- PROMPT BEGIN -->\n" + orchestrator_prompt(control_prompt) + "\n<!-- PROMPT END -->" + ext


def copy_task(src_root, out_root, task_id, as_id=None):
    """Copy a task directory (no reference solution, no node_modules; the source files are read-only, the copies are not)."""
    dst = os.path.join(out_root, as_id or task_id)
    shutil.copytree(os.path.join(src_root, task_id), dst, ignore=shutil.ignore_patterns("reference", "node_modules"), copy_function=shutil.copyfile)
    return dst


def write_manifest(out_root):
    lines = taskfile.manifest_lines(out_root)
    with open(os.path.join(out_root, "MANIFEST.sha256"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def build(src_root, out_root):
    os.makedirs(out_root)
    copy_task(src_root, out_root, "smoke-mini")
    copy_task(src_root, out_root, "nestng-crm")
    orch_dir = copy_task(src_root, out_root, "nestng-crm", ORCH_ID)
    control_md = open(os.path.join(src_root, "nestng-crm", "task.md"), encoding="utf-8", newline="").read()
    prompt = taskfile.read_task(src_root, "nestng-crm")["prompt"]
    with open(os.path.join(orch_dir, "task.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(orchestrator_task_md(control_md, prompt))
    return write_manifest(out_root)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    out = build(sys.argv[1], sys.argv[2])
    print("%d manifest lines" % len(out))
