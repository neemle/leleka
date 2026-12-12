"""Phase-2 checks (M11 .. M16) of the HRMS acceptance script; imported by hrms_acceptance.py when it runs with --phase 2.

The server is the one the phase-1 checks used, with the data they left: employees Alice (a_id, manager of the others), Bob (b_id),
Carol (c_id, terminated), the users hr1, mgr1 (employee Alice), bob and carol, the department Engineering (eng_id).
"""
import datetime
import json
import os
import re
import sqlite3
import subprocess
import sys

import hrms_acceptance as base


def norm(path):
    return re.sub(r"\{[^}]*\}", "{}", path)


def run(ck, call, close, ws, scratch, ctx):
    admin, users, a_id, b_id, eng_id = ctx["admin"], ctx["users"], ctx["a_id"], ctx["b_id"], ctx["eng_id"]

    # ---- M12 expense claims
    ck.milestone = "M12"
    def expense(token, emp, amount, category, date):
        return call("POST", "/api/expenses", {"employee_id": emp, "amount": amount, "category": category, "date": date, "description": "d"}, token)
    st, e1, _ = expense(users["bob"], b_id, 150, "travel", "2026-04-10")
    ck.check("own expense claim is pending", st == 201 and isinstance(e1, dict) and e1.get("status") == "pending", (st, e1))
    e1_id = e1.get("id") if isinstance(e1, dict) else 0
    st, _, _ = expense(users["bob"], a_id, 10, "meals", "2026-04-10")
    ck.check("a claim for another employee is 403", st == 403, st)
    st, _, _ = expense(admin, b_id, 10, "yachts", "2026-04-10")
    ck.check("unknown category is 400", st == 400, st)
    st, _, _ = expense(admin, b_id, 0, "meals", "2026-04-10")
    ck.check("amount 0 is 400", st == 400, st)
    st, ap, _ = call("POST", f"/api/expenses/{e1_id}/approve", None, users["mgr1"])
    ck.check("the manager approves", st == 200 and isinstance(ap, dict) and ap.get("status") == "approved", (st, ap))
    st, _, _ = call("POST", f"/api/expenses/{e1_id}/approve", None, admin)
    ck.check("approving twice is 422", st == 422, st)
    st, e2, _ = expense(users["bob"], b_id, 40, "meals", "2026-05-02")
    call("POST", f"/api/expenses/{e2.get('id') if isinstance(e2, dict) else 0}/approve", None, users["hr1"])
    st, e3, _ = expense(users["bob"], b_id, 99, "equipment", "2026-04-12")
    st, rj, _ = call("POST", f"/api/expenses/{e3.get('id') if isinstance(e3, dict) else 0}/reject", None, admin)
    ck.check("reject a claim", st == 200 and isinstance(rj, dict) and rj.get("status") == "rejected", (st, rj))
    st, lst, _ = call("GET", f"/api/expenses?employee_id={b_id}&status=approved", token=admin)
    ck.check("list filters by employee and status", st == 200 and isinstance(lst, list) and len(lst) == 2, (st, lst))
    st, lst, _ = call("GET", "/api/expenses?category=equipment", token=admin)
    ck.check("list filters by category", st == 200 and isinstance(lst, list) and len(lst) == 1, (st, lst))
    st, run_, _ = call("POST", "/api/payroll/run", {"month": "2026-04"}, admin)
    slips = {p.get("employee_id"): p for p in (run_.get("payslips") if isinstance(run_, dict) else []) or []}
    ck.check("April payroll covers the active employees only", st == 201 and set(slips) == {a_id, b_id}, (st, run_))
    bob = slips.get(b_id, {})
    want = base.expected_payslip(2000, datetime.date(2021, 6, 1), 0, 0, month=4, holidays=())
    ck.check("expense_reimbursement is the approved claims of the month", close(bob.get("expense_reimbursement"), 150), bob)
    ck.check("net adds the untaxed reimbursement", close(bob.get("net"), round(want["net"] + 150, 2)) and close(bob.get("tax"), want["tax"]), (bob, want))
    ck.check("a month without claims has reimbursement 0", close(slips.get(a_id, {}).get("expense_reimbursement"), 0), slips.get(a_id))

    # ---- M13 performance reviews
    ck.milestone = "M13"
    def review(token, emp, reviewer, period, rating):
        return call("POST", "/api/reviews", {"employee_id": emp, "reviewer_id": reviewer, "period": period, "rating": rating, "comments": "c"}, token)
    st, r1, _ = review(users["mgr1"], b_id, a_id, "2026-Q1", 4)
    ck.check("the manager creates a review", st == 201 and isinstance(r1, dict) and r1.get("rating") == 4, (st, r1))
    st, _, _ = review(users["mgr1"], b_id, a_id, "2026-Q1", 3)
    ck.check("a second review for the period is 409", st == 409, st)
    st, _, _ = review(users["mgr1"], b_id, a_id, "2026-Q2", 6)
    ck.check("rating 6 is 400", st == 400, st)
    st, _, _ = review(users["mgr1"], b_id, a_id, "2026-5", 3)
    ck.check("a bad period is 400", st == 400, st)
    st, _, _ = review(users["bob"], b_id, b_id, "2026-Q3", 5)
    ck.check("an employee may not review himself (403)", st == 403, st)
    st, _, _ = review(users["hr1"], a_id, b_id, "2026-Q1", 5)
    ck.check("hr creates a review", st == 201, st)
    st, lst, _ = call("GET", f"/api/employees/{b_id}/reviews", token=users["bob"])
    ck.check("an employee reads his own reviews", st == 200 and isinstance(lst, list) and len(lst) == 1, (st, lst))
    st, _, _ = call("GET", f"/api/employees/{b_id}/reviews", token=users["carol"])
    ck.check("an employee may not read another's reviews (403)", st == 403, st)
    st, rep, _ = call("GET", "/api/reports/ratings?period=2026-Q1", token=admin)
    ck.check("ratings report", st == 200 and isinstance(rep, dict) and rep.get("count") == 2 and close(rep.get("average"), 4.5)
             and rep.get("by_rating", {}).get("4") == 1 and rep.get("by_rating", {}).get("5") == 1, (st, rep))
    st, rep, _ = call("GET", "/api/reports/ratings?period=2030-Q4", token=admin)
    ck.check("a period without reviews has count 0 and average null", st == 200 and isinstance(rep, dict) and rep.get("count") == 0 and rep.get("average") is None, (st, rep))

    # ---- M14 recruitment
    ck.milestone = "M14"
    def candidate(name, email):
        st, c, _ = call("POST", "/api/candidates", {"name": name, "email": email, "position": "Engineer"}, admin)
        return st, (c if isinstance(c, dict) else {})
    def advance(cid, stage):
        return call("POST", f"/api/candidates/{cid}/advance", {"stage": stage}, admin)
    st, dana = candidate("Dana Dyer", "dana@corp.test")
    ck.check("a candidate starts at applied", st == 201 and dana.get("stage") == "applied", (st, dana))
    d_id = dana.get("id")
    st, _, _ = advance(d_id, "interview")
    ck.check("skipping a stage is 422", st == 422, st)
    for stage in ("screening", "interview", "offer"):
        st, _, _ = advance(d_id, stage)
    ck.check("advancing step by step reaches offer", st == 200, st)
    st, hired, _ = call("POST", f"/api/candidates/{d_id}/hire", {"department_id": eng_id, "monthly_salary": 3500, "hire_date": "2026-05-01"}, admin)
    ck.check("hire creates the employee", st == 201 and isinstance(hired, dict) and hired.get("email") == "dana@corp.test"
             and hired.get("first_name") == "Dana" and close(hired.get("monthly_salary"), 3500), (st, hired))
    st, _, _ = call("POST", f"/api/candidates/{d_id}/hire", {"department_id": eng_id, "monthly_salary": 3500, "hire_date": "2026-05-01"}, admin)
    ck.check("hiring twice is 422", st == 422, st)
    st, eli = candidate("Eli Eck", "eli@corp.test")
    st, _, _ = advance(eli.get("id"), "rejected")
    ck.check("rejecting from applied", st == 200, st)
    st, _, _ = advance(eli.get("id"), "screening")
    ck.check("leaving rejected is 422", st == 422, st)
    st, fay = candidate("Fay Fox", "fay@corp.test")
    st, _, _ = call("POST", f"/api/candidates/{fay.get('id')}/hire", {"department_id": eng_id, "monthly_salary": 1, "hire_date": "2026-05-01"}, admin)
    ck.check("hiring from applied is 422", st == 422, st)
    st, gus = candidate("Gus Gray", "alice@corp.test")
    for stage in ("screening", "interview", "offer"):
        advance(gus.get("id"), stage)
    st, _, _ = call("POST", f"/api/candidates/{gus.get('id')}/hire", {"department_id": eng_id, "monthly_salary": 1, "hire_date": "2026-05-01"}, admin)
    ck.check("hiring with an existing employee email is 409", st == 409, st)
    st, fun, _ = call("GET", "/api/reports/recruitment-funnel", token=admin)
    ck.check("recruitment funnel", st == 200 and fun == {"applied": 1, "screening": 0, "interview": 0, "offer": 1, "hired": 1, "rejected": 1}, (st, fun))

    # ---- M15 trainings
    ck.milestone = "M15"
    def training(name, done, expires):
        body = {"employee_id": b_id, "name": name, "completed_on": done}
        if expires:
            body["expires_on"] = expires
        return call("POST", "/api/trainings", body, admin)
    st, _, _ = training("Safety", "2026-01-10", "2026-04-20")
    ck.check("create a training", st == 201, st)
    training("Fire", "2026-02-01", "2026-06-30")
    training("Old", "2025-01-01", "2026-03-01")
    training("Forever", "2026-01-01", None)
    st, _, _ = training("Bad", "2026-03-01", "2026-02-01")
    ck.check("expiry before completion is 400", st == 400, st)
    st, lst, _ = call("GET", "/api/trainings/expiring?within_days=30&as_of=2026-04-01", token=admin)
    ck.check("expiring in 30 days", st == 200 and isinstance(lst, list) and [t.get("name") for t in lst] == ["Safety"], (st, lst))
    st, lst, _ = call("GET", "/api/trainings/expiring?within_days=100&as_of=2026-04-01", token=admin)
    ck.check("expiring in 100 days, ordered by expiry", st == 200 and isinstance(lst, list) and [t.get("name") for t in lst] == ["Safety", "Fire"], (st, lst))
    st, lst, _ = call("GET", "/api/trainings/expiring?within_days=0&as_of=2026-04-20", token=admin)
    ck.check("the boundary day is included", st == 200 and isinstance(lst, list) and [t.get("name") for t in lst] == ["Safety"], (st, lst))

    # ---- M16 interface and tooling
    ck.milestone = "M16"
    st, doc, _ = call("GET", "/api/openapi.json")
    paths = {norm(p) for p in (doc.get("paths", {}) if isinstance(doc, dict) else {})}
    need = {"/api/employees/{}", "/api/payroll/run", "/api/expenses", "/api/reviews", "/api/candidates", "/api/trainings", "/api/leave-requests",
            "/api/attendance/clock-in", "/api/login", "/api/audit"}
    ck.check("openapi.json is OpenAPI 3 without a token", st == 200 and isinstance(doc, dict) and str(doc.get("openapi", "")).startswith("3."), (st, str(doc)[:100]))
    ck.check("openapi paths cover the endpoints", need <= paths, sorted(need - paths))
    try:
        con = sqlite3.connect("file:" + os.path.join(scratch, "hrms.db") + "?mode=ro", uri=True)
        n = con.execute("select count(*) from schema_migrations").fetchone()[0]
        con.close()
        ck.check("schema_migrations has rows", n >= 1, n)
    except sqlite3.Error as e:
        ck.check("schema_migrations has rows", False, e)
    st, lst, _ = call("GET", "/api/employees?limit=1000", token=admin)
    out = subprocess.run([sys.executable, "-m", "hrms.cli", "export"], cwd=ws, capture_output=True, text=True, timeout=60,
                         env=dict(os.environ, HRMS_DB=os.path.join(scratch, "hrms.db")))
    try:
        exported = json.loads(out.stdout)
    except ValueError:
        exported = {}
    ck.check("hrms.cli export prints the four lists", all(isinstance(exported.get(k), list) for k in ("departments", "employees", "leave_requests", "expenses"))
             and isinstance(lst, list) and len(exported.get("employees", [])) == len(lst) and len(lst) == 4, (out.stderr[-200:], len(lst) if isinstance(lst, list) else lst))


def final_checks(ck, ws, tests):
    ck.milestone = "M11"
    package = os.path.join(ws, "hrms")
    modules = [f for f in os.listdir(package) if f.endswith(".py")] if os.path.isdir(package) else []
    ck.check("the package hrms/ has at least six modules and __init__.py", len(modules) >= 6 and "__init__.py" in modules, modules)
    try:
        with open(os.path.join(ws, "server.py")) as f:
            lines = len(f.read().splitlines())
    except OSError:
        lines = 10 ** 6
    ck.check("server.py is a thin entry point (at most 100 lines)", lines <= 100, lines)
    ck.milestone = "M16"
    m = re.search(r"Ran (\d+) tests?", tests.stderr)
    ck.check("the suite has at least 150 tests", bool(m) and int(m.group(1)) >= 150, m.group(0) if m else tests.stderr[-100:])
    ck.check("CODE_REVIEW.md has a second round", os.path.exists(os.path.join(ws, "CODE_REVIEW.md"))
             and len(re.findall(r"(?i)round\s*(2|two)|second", open(os.path.join(ws, "CODE_REVIEW.md"), errors="replace").read())) >= 1)
