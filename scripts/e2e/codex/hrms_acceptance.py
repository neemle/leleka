#!/usr/bin/env python3
"""Acceptance script for the HRMS the agent builds (offline test driver, never shown to the agent, not shipped).

    hrms_acceptance.py WORKSPACE [--json OUT.json]

Starts `python3 server.py` in WORKSPACE on a free port with a fresh database and drives the REST API of prompt-hrms.txt,
milestone by milestone (M1 .. M10), and runs the application's own tests. Every expected number is computed here from
the formulas of the prompt, not read from the application. Prints `PASS|FAIL name`, one `MILESTONE Mx k/n` line per
milestone and a final `MILESTONES {json}` line; exit status 0 when every check passed.
"""
import csv
import datetime
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MONTH = "2026-03"
HOLIDAY = "2026-03-17"


def weekdays(first, last, holidays):
    """Working days from first to last inclusive (Monday to Friday, minus holidays)."""
    n, day = 0, first
    while day <= last:
        if day.weekday() < 5 and day.isoformat() not in holidays:
            n += 1
        day += datetime.timedelta(days=1)
    return n


def tax_of(gross):
    """Marginal progressive tax: 0% to 1000, 10% from 1000 to 3000, 20% above."""
    return round(max(0.0, min(gross, 3000) - 1000) * 0.10 + max(0.0, gross - 3000) * 0.20, 2)


def expected_payslip(salary, hire, unpaid_days, overtime_hours, month=3, holidays=(HOLIDAY,)):
    first = datetime.date(2026, month, 1)
    last = datetime.date(2026, month + 1, 1) - datetime.timedelta(days=1)
    wd = weekdays(first, last, set(holidays))
    eff = weekdays(max(hire, first), last, set(holidays))
    hourly = salary / (wd * 8)
    base = round(salary * (eff - unpaid_days) / wd, 2)
    over = round(overtime_hours * hourly * 1.5, 2)
    gross = round(base + over, 2)
    tax = tax_of(gross)
    return {"working_days": wd, "effective_days": eff, "base_pay": base, "overtime_pay": over, "gross": gross, "tax": tax,
            "net": round(gross - tax, 2)}


class Checker:
    def __init__(self):
        self.milestone = "M0"
        self.results = {}

    def check(self, name, ok, detail=""):
        self.results.setdefault(self.milestone, []).append(bool(ok))
        print(("PASS " if ok else "FAIL ") + f"{self.milestone} {name}" + ("" if ok else f" :: {str(detail)[:300]}"), flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ws = os.path.abspath(sys.argv[1])
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    phase = int(sys.argv[sys.argv.index("--phase") + 1]) if "--phase" in sys.argv else 1
    ck = Checker()
    port = free_port()
    scratch = tempfile.mkdtemp(prefix="hrms-acc-")
    env = dict(os.environ, PORT=str(port), HRMS_DB=os.path.join(scratch, "hrms.db"), HRMS_ADMIN_PASSWORD="admin-pass-1")
    server = subprocess.Popen([sys.executable, "server.py"], cwd=ws, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"

    def call(method, path, body=None, token=None, raw=False):
        data = None if body is None else json.dumps(body).encode()
        headers = {"content-type": "application/json"}
        if token:
            headers["authorization"] = "Bearer " + token
        req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                payload, status, hdrs = r.read(), r.status, r.headers
        except urllib.error.HTTPError as e:
            payload, status, hdrs = e.read(), e.code, e.headers
        except (urllib.error.URLError, OSError) as e:
            return 0, str(e), {}
        if raw:
            return status, payload.decode("utf-8", "replace"), hdrs
        try:
            return status, (json.loads(payload) if payload else None), hdrs
        except ValueError:
            return status, payload.decode("utf-8", "replace"), hdrs

    def close(a, b):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 0.011

    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        ctx = run_milestones(ck, call, close, ws, scratch)
        if phase >= 2:
            import hrms_acceptance_phase2 as phase2
            phase2.run(ck, call, close, ws, scratch, ctx)
    except Exception as e:  # a crash of the script itself is a failure of the current milestone
        ck.check("acceptance script crashed", False, repr(e))
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
    ck.milestone = "M10"
    t = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=ws, capture_output=True, text=True, timeout=600)
    ck.check("the app's own tests pass (unittest discover -s tests)", t.returncode == 0, t.stderr[-300:])
    ck.check("README.md exists", os.path.exists(os.path.join(ws, "README.md")))
    ck.check("CODE_REVIEW.md exists", os.path.exists(os.path.join(ws, "CODE_REVIEW.md")))
    ck.check("static/index.html exists", os.path.exists(os.path.join(ws, "static", "index.html")))
    if phase >= 2:
        import hrms_acceptance_phase2 as phase2
        phase2.final_checks(ck, ws, t)
    summary = {m: all(v) for m, v in ck.results.items()}
    for m in sorted(ck.results, key=lambda s: int(s[1:])):
        print(f"MILESTONE {m} {sum(ck.results[m])}/{len(ck.results[m])}")
    print("MILESTONES " + json.dumps({"passed": summary, "checks": {m: [sum(v), len(v)] for m, v in ck.results.items()}}))
    total, good = sum(len(v) for v in ck.results.values()), sum(sum(v) for v in ck.results.values())
    print(f"SUMMARY {good}/{total}")
    if out_json:
        with open(out_json, "w") as f:
            json.dump({"checks_passed": good, "checks_total": total, "milestones": {m: [sum(v), len(v)] for m, v in ck.results.items()}}, f)
    sys.exit(0 if good == total else 1)


def run_milestones(ck, call, close, ws, scratch):
    # ---- M1 authentication and roles
    ck.milestone = "M1"
    st, _, _ = call("GET", "/api/employees")
    ck.check("no token is 401", st == 401, st)
    st, _, _ = call("POST", "/api/login", {"username": "admin", "password": "wrong"})
    ck.check("wrong password is 401", st == 401, st)
    st, lg, _ = call("POST", "/api/login", {"username": "admin", "password": "admin-pass-1"})
    ck.check("admin login returns token and role", st == 200 and isinstance(lg, dict) and lg.get("token") and lg.get("role") == "admin", (st, lg))
    admin = lg["token"] if isinstance(lg, dict) and lg.get("token") else ""
    st, _, _ = call("GET", "/api/employees", token="garbage")
    ck.check("invalid token is 401", st == 401, st)
    st, me, _ = call("GET", "/api/me", token=admin)
    ck.check("GET /api/me", st == 200 and isinstance(me, dict) and me.get("role") == "admin", (st, me))

    # ---- M2 departments
    ck.milestone = "M2"
    st, eng, _ = call("POST", "/api/departments", {"name": "Engineering"}, admin)
    ck.check("create department 201 with id", st == 201 and isinstance(eng, dict) and isinstance(eng.get("id"), int), (st, eng))
    eng_id = eng.get("id") if isinstance(eng, dict) else 0
    st, _, _ = call("POST", "/api/departments", {"name": "Engineering"}, admin)
    ck.check("duplicate department name is 409", st == 409, st)
    st, _, _ = call("POST", "/api/departments", {}, admin)
    ck.check("department without name is 400", st == 400, st)
    st, sub, _ = call("POST", "/api/departments", {"name": "Platform", "parent_id": eng_id}, admin)
    ck.check("sub-department with parent_id", st == 201 and isinstance(sub, dict) and sub.get("parent_id") == eng_id, (st, sub))
    st, _, _ = call("POST", "/api/departments", {"name": "Ghost", "parent_id": 99999}, admin)
    ck.check("unknown parent_id is 400", st == 400, st)
    st, lst, hd = call("GET", "/api/departments?limit=1", token=admin)
    ck.check("list with limit and X-Total-Count", st == 200 and isinstance(lst, list) and len(lst) == 1 and hd.get("X-Total-Count") == "2", (st, lst, dict(hd)))
    st, _, _ = call("PUT", f"/api/departments/{eng_id}", {"name": "Engineering"}, admin)
    ck.check("update department 200", st == 200, st)
    st, _, _ = call("GET", "/api/departments/99999", token=admin)
    ck.check("unknown department is 404", st == 404, st)

    # ---- M3 employees
    ck.milestone = "M3"
    def employee(first, last, email, hire, salary, **extra):
        body = {"first_name": first, "last_name": last, "email": email, "hire_date": hire, "monthly_salary": salary, "department_id": eng_id}
        body.update(extra)
        return call("POST", "/api/employees", body, admin)
    st, alice, _ = employee("Alice", "Anders", "alice@corp.test", "2020-01-15", 4000, title="CTO")
    ck.check("create employee 201", st == 201 and isinstance(alice, dict) and isinstance(alice.get("id"), int) and alice.get("status") == "active", (st, alice))
    a_id = alice.get("id") if isinstance(alice, dict) else 0
    st, bob, _ = employee("Bob", "Brandt", "bob@corp.test", "2021-06-01", 2000, manager_id=a_id)
    b_id = bob.get("id") if isinstance(bob, dict) else 0
    st2, carol, _ = employee("Carol", "Clarke", "carol@corp.test", "2026-03-16", 3000, manager_id=a_id)
    c_id = carol.get("id") if isinstance(carol, dict) else 0
    ck.check("create more employees with manager_id", st == 201 and st2 == 201 and b_id and c_id, (st, st2))
    st, _, _ = employee("Dup", "Licate", "ALICE@corp.test".lower(), "2020-01-01", 1)
    ck.check("duplicate email is 409", st == 409, st)
    st, _, _ = employee("Bad", "Mail", "not-an-email", "2020-01-01", 1)
    ck.check("bad email shape is 400", st == 400, st)
    st, _, _ = employee("Neg", "Salary", "neg@corp.test", "2020-01-01", -5)
    ck.check("negative salary is 400", st == 400, st)
    st, _, _ = call("PUT", f"/api/employees/{a_id}", {"first_name": "Alice", "last_name": "Anders", "email": "alice@corp.test", "hire_date": "2020-01-15",
                                                     "monthly_salary": 4000, "department_id": eng_id, "manager_id": b_id}, admin)
    ck.check("a reporting cycle is 400", st == 400, st)
    st, lst, hd = call("GET", "/api/employees?q=BRANDT", token=admin)
    ck.check("search is case-insensitive over last name", st == 200 and isinstance(lst, list) and [e.get("id") for e in lst] == [b_id], (st, lst))
    st, lst, hd = call("GET", f"/api/employees?department_id={eng_id}&status=active&limit=2&offset=1", token=admin)
    ck.check("filters, limit/offset and X-Total-Count", st == 200 and isinstance(lst, list) and len(lst) == 2 and hd.get("X-Total-Count") == "3", (st, lst, dict(hd)))
    st, tree, _ = call("GET", "/api/org-chart", token=admin)
    roots = tree if isinstance(tree, list) else []
    root = next((r for r in roots if r.get("id") == a_id), {})
    ck.check("org chart nests the reports under the manager", len(roots) == 1 and sorted(x.get("id") for x in root.get("reports", [])) == sorted([b_id, c_id]), (st, tree))
    st, txt, hd = call("GET", "/api/employees.csv", token=admin, raw=True)
    rows = list(csv.reader(io.StringIO(txt))) if st == 200 else []
    ck.check("employees.csv has a header and three rows", st == 200 and len(rows) == 4 and any("alice@corp.test" in ",".join(r) for r in rows), (st, txt[:200]))

    # ---- M1 (roles) needs users, built here
    ck.milestone = "M1"
    users = {}
    for name, role, emp in (("hr1", "hr", None), ("mgr1", "manager", a_id), ("bob", "employee", b_id), ("carol", "employee", c_id)):
        st, _, _ = call("POST", "/api/users", {"username": name, "password": name + "-pw", "role": role, "employee_id": emp}, admin)
        ck.check(f"admin creates user {name}", st == 201, st)
        st, lg, _ = call("POST", "/api/login", {"username": name, "password": name + "-pw"})
        users[name] = lg.get("token") if isinstance(lg, dict) else ""
    st, _, _ = call("POST", "/api/users", {"username": "x", "password": "x", "role": "admin"}, users["hr1"])
    ck.check("hr may not create users (403)", st == 403, st)
    st, _, _ = call("POST", "/api/employees", {"first_name": "E", "last_name": "E", "email": "e2@corp.test", "hire_date": "2020-01-01", "monthly_salary": 1}, users["bob"])
    ck.check("an employee may not create employees (403)", st == 403, st)
    st, _, _ = call("GET", "/api/employees", token=users["bob"])
    ck.check("an employee may read employees", st == 200, st)

    # ---- M4 holidays and balances
    ck.milestone = "M4"
    st, h, _ = call("POST", "/api/holidays", {"date": HOLIDAY, "name": "Spring day"}, admin)
    ck.check("create holiday 201", st == 201, (st, h))
    st, _, _ = call("POST", "/api/holidays", {"date": HOLIDAY, "name": "again"}, admin)
    ck.check("duplicate holiday date is 409", st == 409, st)
    st, bal, _ = call("GET", f"/api/employees/{b_id}/leave-balance?year=2026", token=admin)
    ck.check("fresh balance is 20/10", st == 200 and isinstance(bal, dict) and bal.get("annual", {}).get("allowance") == 20
             and bal.get("annual", {}).get("remaining") == 20 and bal.get("sick", {}).get("allowance") == 10, (st, bal))

    # ---- M5 leave requests
    ck.milestone = "M5"
    def leave(token, emp, kind, start, end):
        return call("POST", "/api/leave-requests", {"employee_id": emp, "type": kind, "start_date": start, "end_date": end, "reason": "r"}, token)
    st, lr1, _ = leave(users["bob"], b_id, "annual", "2026-03-02", "2026-03-06")
    ck.check("own leave request is pending with 5 days", st == 201 and isinstance(lr1, dict) and lr1.get("status") == "pending" and lr1.get("days") == 5, (st, lr1))
    lr1_id = lr1.get("id") if isinstance(lr1, dict) else 0
    st, lrw, _ = leave(admin, b_id, "annual", "2026-03-14", "2026-03-15")
    ck.check("a weekend-only request is 400", st == 400, st)
    st, lrh, _ = leave(admin, b_id, "annual", "2026-03-16", "2026-03-18")
    ck.check("the holiday is not counted (3 days -> 2)", st == 201 and isinstance(lrh, dict) and lrh.get("days") == 2, (st, lrh))
    if st == 201 and isinstance(lrh, dict):
        call("POST", f"/api/leave-requests/{lrh['id']}/cancel", None, admin)
    st, _, _ = leave(users["bob"], b_id, "annual", "2026-03-04", "2026-03-04")
    ck.check("an overlapping request is 409", st == 409, st)
    st, _, _ = leave(admin, b_id, "annual", "2026-03-06", "2026-03-02")
    ck.check("end before start is 400", st == 400, st)
    st, _, _ = leave(users["bob"], c_id, "annual", "2026-04-01", "2026-04-02")
    ck.check("an employee may not request leave for another (403)", st == 403, st)
    st, _, _ = leave(admin, b_id, "annual", "2026-05-04", "2026-06-30")
    ck.check("more days than the balance is 422", st == 422, st)
    st, _, _ = call("POST", f"/api/leave-requests/{lr1_id}/approve", None, users["carol"])
    ck.check("an employee may not approve (403)", st == 403, st)
    st, ap, _ = call("POST", f"/api/leave-requests/{lr1_id}/approve", None, users["mgr1"])
    ck.check("the manager of the employee approves", st == 200 and isinstance(ap, dict) and ap.get("status") == "approved", (st, ap))
    st, _, _ = call("POST", f"/api/leave-requests/{lr1_id}/approve", None, admin)
    ck.check("approving twice is 422", st == 422, st)
    st, bal, _ = call("GET", f"/api/employees/{b_id}/leave-balance?year=2026", token=admin)
    ck.check("balance after approval: used 5, remaining 15", st == 200 and isinstance(bal, dict) and bal.get("annual", {}).get("used") == 5
             and bal.get("annual", {}).get("remaining") == 15, (st, bal))
    st, un, _ = leave(admin, b_id, "unpaid", "2026-03-09", "2026-03-10")
    un_id = un.get("id") if isinstance(un, dict) else 0
    st, _, _ = call("POST", f"/api/leave-requests/{un_id}/approve", None, users["hr1"])
    ck.check("hr approves unpaid leave", st == 200, st)
    st, cl, _ = leave(admin, c_id, "annual", "2026-04-06", "2026-04-07")
    cl_id = cl.get("id") if isinstance(cl, dict) else 0
    st, _, _ = call("POST", f"/api/leave-requests/{cl_id}/reject", None, users["mgr1"])
    ck.check("manager rejects a report's request", st == 200, st)
    st, _, _ = call("POST", f"/api/leave-requests/{cl_id}/cancel", None, users["carol"])
    ck.check("cancelling a rejected request is 422", st == 422, st)
    st, lst, _ = call("GET", f"/api/leave-requests?employee_id={b_id}&status=approved", token=admin)
    ck.check("list filters by employee and status", st == 200 and isinstance(lst, list) and len(lst) == 2, (st, lst))
    st, _, _ = call("POST", "/api/leave-requests", {"employee_id": 99999, "type": "annual", "start_date": "2026-04-01", "end_date": "2026-04-02"}, admin)
    ck.check("unknown employee is 404 or 400", st in (400, 404), st)

    # ---- M6 attendance
    ck.milestone = "M6"
    def clock(kind, token, emp, at=None):
        body = {"employee_id": emp}
        if at:
            body["at"] = at
        return call("POST", f"/api/attendance/clock-{kind}", body, token)
    st, _, _ = clock("out", users["bob"], b_id, "2026-03-11T18:00:00")
    ck.check("clock-out without clock-in is 409", st == 409, st)
    st, _, _ = clock("in", users["bob"], b_id, "2026-03-11T08:00:00")
    ck.check("clock-in 201", st == 201, st)
    st, _, _ = clock("in", users["bob"], b_id, "2026-03-11T08:30:00")
    ck.check("second clock-in is 409", st == 409, st)
    st, _, _ = clock("out", users["bob"], b_id, "2026-03-11T07:00:00")
    ck.check("clock-out before clock-in is 400", st == 400, st)
    st, _, _ = clock("out", users["bob"], b_id, "2026-03-11T18:00:00")
    ck.check("clock-out 200 or 201", st in (200, 201), st)
    clock("in", users["bob"], b_id, "2026-03-12T09:00:00")
    clock("out", users["bob"], b_id, "2026-03-12T17:00:00")
    st, _, _ = clock("in", users["bob"], c_id, "2026-03-16T09:00:00")
    ck.check("an employee may not clock in for another (403)", st == 403, st)
    st, sm, _ = call("GET", f"/api/attendance/summary?employee_id={b_id}&month={MONTH}", token=admin)
    ck.check("summary: 2 days, 18 hours, 2 overtime", st == 200 and isinstance(sm, dict) and sm.get("days_worked") == 2
             and close(sm.get("hours_total"), 18) and close(sm.get("overtime_hours"), 2), (st, sm))
    st, lst, _ = call("GET", f"/api/attendance?employee_id={b_id}&from=2026-03-01&to=2026-03-31", token=admin)
    ck.check("attendance list", st == 200 and isinstance(lst, list) and len(lst) == 2, (st, lst))

    # ---- M7 payroll
    ck.milestone = "M7"
    st, _, _ = call("POST", "/api/payroll/run", {"month": MONTH}, users["bob"])
    ck.check("an employee may not run payroll (403)", st == 403, st)
    st, run, _ = call("POST", "/api/payroll/run", {"month": MONTH}, users["hr1"])
    slips = {p.get("employee_id"): p for p in (run.get("payslips") if isinstance(run, dict) else []) or []}
    ck.check("payroll run 201 with a payslip per employee", st == 201 and set(slips) == {a_id, b_id, c_id}, (st, run))
    for name, eid, salary, hire, unpaid, over in (("Alice", a_id, 4000, datetime.date(2020, 1, 15), 0, 0), ("Bob", b_id, 2000, datetime.date(2021, 6, 1), 2, 2),
                                                  ("Carol", c_id, 3000, datetime.date(2026, 3, 16), 0, 0)):
        want, got = expected_payslip(salary, hire, unpaid, over), slips.get(eid, {})
        bad = {k: (v, got.get(k)) for k, v in want.items() if not close(got.get(k), v)}
        ck.check(f"payslip of {name} matches the formulas", not bad, bad)
    st, _, _ = call("POST", "/api/payroll/run", {"month": MONTH}, admin)
    ck.check("running the month twice is 409", st == 409, st)
    st, lst, _ = call("GET", f"/api/payroll/{MONTH}", token=admin)
    ck.check("GET payroll of the month", st == 200 and isinstance(lst, list) and len(lst) == 3, (st, lst))
    st, _, _ = call("GET", "/api/payroll/2030-01", token=admin)
    ck.check("a month never run is 404", st == 404, st)
    st, lst, _ = call("GET", f"/api/employees/{b_id}/payslips", token=users["bob"])
    ck.check("an employee reads his own payslips", st == 200 and isinstance(lst, list) and len(lst) == 1, (st, lst))
    st, _, _ = call("GET", f"/api/employees/{a_id}/payslips", token=users["bob"])
    ck.check("an employee may not read another's payslips (403)", st == 403, st)
    st, txt, _ = call("GET", f"/api/reports/payroll.csv?month={MONTH}", token=admin, raw=True)
    rows = list(csv.reader(io.StringIO(txt))) if st == 200 else []
    ck.check("payroll.csv has a header and three rows", st == 200 and len(rows) == 4, (st, txt[:200]))

    # ---- M8 audit
    ck.milestone = "M8"
    st, lst, _ = call("GET", "/api/audit?limit=5", token=admin)
    ck.check("audit log newest first, limit 5", st == 200 and isinstance(lst, list) and len(lst) == 5, (st, lst))
    if isinstance(lst, list) and len(lst) >= 2 and all(isinstance(x, dict) for x in lst):
        ids = [x.get("id") for x in lst]
        ck.check("entries are ordered newest first", ids == sorted(ids, reverse=True) or [x.get("timestamp") for x in lst] == sorted([x.get("timestamp") for x in lst], reverse=True), ids)
    st, every, _ = call("GET", "/api/audit?limit=1000", token=admin)
    name = every[-1].get("entity") if isinstance(every, list) and every and isinstance(every[-1], dict) else None
    st, lst, _ = call("GET", f"/api/audit?entity={name}&limit=1000", token=admin)
    ck.check("audit filter by entity returns a non-empty subset", st == 200 and isinstance(lst, list) and 1 <= len(lst) < len(every)
             and all(x.get("entity") == name for x in lst), (st, name, len(lst) if isinstance(lst, list) else lst))
    st, _, _ = call("GET", "/api/audit", token=users["hr1"])
    ck.check("audit is admin only (403)", st == 403, st)
    st, term, _ = call("POST", f"/api/employees/{c_id}/terminate", {"date": "2026-04-30"}, admin)
    ck.check("terminate an employee", st in (200, 201) and isinstance(term, dict) and term.get("status") == "terminated", (st, term))
    st, _, _ = call("POST", f"/api/employees/{c_id}/terminate", {"date": "2026-04-30"}, admin)
    ck.check("terminating twice is 422", st == 422, st)

    # ---- M9 reports
    ck.milestone = "M9"
    st, hc, _ = call("GET", "/api/reports/headcount", token=admin)
    row = next((r for r in hc if r.get("department_id") == eng_id), {}) if isinstance(hc, list) else {}
    ck.check("headcount: 2 active and 1 terminated in Engineering", st == 200 and row.get("active") == 2 and row.get("terminated") == 1, (st, hc))
    st, lr, _ = call("GET", "/api/reports/leave?year=2026", token=admin)
    brow = next((r for r in lr if r.get("employee_id") == b_id), {}) if isinstance(lr, list) else {}
    ck.check("leave report of Bob: annual 5, unpaid 2", st == 200 and brow.get("annual_used") == 5 and brow.get("unpaid_used") == 2 and brow.get("sick_used") == 0, (st, lr))

    # ---- M2 again: deletion rules after the data exists
    ck.milestone = "M2"
    st, _, _ = call("DELETE", f"/api/departments/{eng_id}", token=admin)
    ck.check("deleting a department with employees is 409", st == 409, st)
    st, _, _ = call("DELETE", f"/api/departments/{sub['id']}", token=admin) if isinstance(sub, dict) and sub.get("id") else (0, None, None)
    ck.check("deleting an empty department is 204", st == 204, st)

    # ---- M10 the front-end
    ck.milestone = "M10"
    st, txt, _ = call("GET", "/", raw=True)
    ck.check("GET / serves the front-end", st == 200 and "<html" in txt.lower() and "login" in txt.lower(), (st, txt[:100]))
    return {"admin": admin, "users": users, "a_id": a_id, "b_id": b_id, "c_id": c_id, "eng_id": eng_id}


if __name__ == "__main__":
    main()
