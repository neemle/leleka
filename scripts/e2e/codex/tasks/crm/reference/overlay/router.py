"""Request routing: turns (method, path, body) into a Response."""

import csv
import io
import os
from urllib.parse import parse_qs, unquote, urlparse

from errors import MethodNotAllowedError, NotFoundError, ValidationError
from models import RESOURCES
from responses import CONTENT_TYPES, FileResponse, Response, error_response
from validation import (
    MAX_NOTE_LEN,
    clean_text,
    parse_id,
    parse_int_param,
    require_object,
)


def pagination(query):
    """Extract limit/offset from a query string (limit absent means "all")."""
    limit = parse_int_param(query["limit"], "limit", 0) if query.get("limit") is not None else None
    offset = parse_int_param(query.get("offset", "0"), "offset", 0)
    return limit, offset


def render_csv(resource, records):
    """Render records as CSV with a header row and RFC 4180 quoting."""
    columns = RESOURCES[resource]["csv_columns"]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(columns)
    for record in records:
        writer.writerow(["" if record.get(column) is None else record.get(column) for column in columns])
    return buffer.getvalue().encode("utf-8")


class CRMApp:
    """Transport agnostic dispatcher: everything except the socket."""

    def __init__(self, store, static_dir):
        self.store = store
        self.static_dir = static_dir

    def handle(self, method, raw_path, body=None):
        method = method.upper()
        parsed = urlparse(raw_path)
        path = unquote(parsed.path) or "/"
        query = {}
        for key, values in parse_qs(parsed.query, keep_blank_values=True).items():
            query[key] = values[-1]
        try:
            if path.startswith("/api/"):
                return self.handle_api(method, path, query, body)
            return self.serve_static(method, path)
        except (ValidationError, NotFoundError, MethodNotAllowedError) as exc:
            return error_response(exc)

    def serve_static(self, method, path):
        if method not in ("GET", "HEAD"):
            raise MethodNotAllowedError(("GET", "HEAD"))
        if path in ("/", "/index.html"):
            relative = "index.html"
        elif path.startswith("/static/"):
            relative = path[len("/static/"):]
        else:
            raise NotFoundError("%s not found" % path)
        root = os.path.realpath(self.static_dir)
        target = os.path.realpath(os.path.join(root, relative))
        if target != root and not target.startswith(root + os.sep):
            raise NotFoundError("%s not found" % path)
        if not os.path.isfile(target):
            raise NotFoundError("%s not found" % path)
        with open(target, "rb") as handle:
            content = handle.read()
        content_type = CONTENT_TYPES.get(os.path.splitext(target)[1].lower(), "application/octet-stream")
        return FileResponse(200, content, content_type)

    def handle_api(self, method, path, query, body):
        parts = [part for part in path.split("/") if part]
        if parts == ["api", "pipeline"]:
            if method != "GET":
                raise MethodNotAllowedError(("GET",))
            return Response(200, self.store.pipeline())
        if parts == ["api", "activity"]:
            return self.activity(method, query)
        if len(parts) == 2 and parts[1].endswith(".csv"):
            return self.export_csv(method, parts[1][: -len(".csv")], query)
        if len(parts) >= 2 and parts[1] in RESOURCES:
            resource = parts[1]
            if len(parts) == 2:
                return self.collection(method, resource, query, body)
            if len(parts) == 3:
                return self.record(method, resource, parts[2], body)
            if len(parts) == 4 and parts[1] == "deals" and parts[3] == "notes":
                return self.notes(method, parts[2], body, query)
        raise NotFoundError("%s not found" % path)

    def activity(self, method, query):
        if method != "GET":
            raise MethodNotAllowedError(("GET",))
        limit, offset = pagination(query)
        deal_id = None
        if query.get("deal_id"):
            deal_id = parse_int_param(query["deal_id"], "deal_id", 1)
        entries, total = self.store.list_activity(
            limit=limit, offset=offset, deal_id=deal_id, entity=query.get("entity") or None
        )
        return Response(200, entries, {"X-Total-Count": str(total)})

    def export_csv(self, method, resource, query):
        if resource not in RESOURCES:
            raise NotFoundError("/api/%s.csv not found" % resource)
        if method not in ("GET", "HEAD"):
            raise MethodNotAllowedError(("GET", "HEAD"))
        limit, offset = pagination(query)
        records, _total = self.store.list(
            resource,
            q=query.get("q") or None,
            stage=query.get("stage") or None,
            limit=limit,
            offset=offset,
        )
        filename = "%s.csv" % resource
        return FileResponse(
            200,
            render_csv(resource, records),
            CONTENT_TYPES[".csv"],
            {"Content-Disposition": 'attachment; filename="%s"' % filename},
        )

    def collection(self, method, resource, query, body):
        if method == "GET":
            limit, offset = pagination(query)
            records, total = self.store.list(
                resource,
                q=query.get("q") or None,
                stage=query.get("stage") or None,
                limit=limit,
                offset=offset,
            )
            return Response(200, records, {"X-Total-Count": str(total)})
        if method == "POST":
            values = RESOURCES[resource]["validate"](self.store, require_object(body))
            for column, factory in RESOURCES[resource].get("auto", {}).items():
                values[column] = factory()
            record = self.store.create(resource, values, log_action="create")
            return Response(201, record)
        raise MethodNotAllowedError(("GET", "POST"))

    def record(self, method, resource, raw_id, body):
        record_id = parse_id(raw_id)
        if method == "GET":
            return Response(200, self.store.get(resource, record_id))
        if method == "PUT":
            values = RESOURCES[resource]["validate"](self.store, require_object(body))
            record = self.store.update(resource, record_id, values, log_action="update")
            return Response(200, record)
        if method == "DELETE":
            record = self.store.delete(resource, record_id, log_action="delete")
            return Response(204)
        raise MethodNotAllowedError(("GET", "PUT", "DELETE"))

    def notes(self, method, raw_id, body, query=None):
        deal_id = parse_id(raw_id)
        if method == "GET":
            limit, offset = pagination(query)
            notes, total = self.store.list_notes(deal_id, limit=limit, offset=offset)
            return Response(200, notes, {"X-Total-Count": str(total)})
        if method == "POST":
            text = clean_text(
                require_object(body).get("body"), "body", required=True, max_len=MAX_NOTE_LEN
            )
            note = self.store.add_note(deal_id, text, log_action="create")
            return Response(201, note)
        raise MethodNotAllowedError(("GET", "POST"))
