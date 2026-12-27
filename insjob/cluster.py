"""The Slurm cluster next to the INS servers, read from its public Grafana dashboard.

insjob does not submit there. It only shows which GPUs are free and which jobs run or wait.
The dashboard is public, so this needs no login; it knows job ids and owners, but no job
names. Times are unix seconds: 0 means "now", None means "not known" (no time limit, not
planned yet).
"""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PANELS = {"free": 1, "next_free": 2, "next_node": 3, "queue_clears": 6, "gpus": 7, "nodes": 8,
          "running": 12, "waiting": 13, "bookings": 14}
REQUIRED = {"free", "gpus", "running", "waiting"}  # the rest may be missing
NODE_FIELDS = {"A": "cpu_alloc", "B": "cpu_load", "C": "mem_alloc", "D": "mem_used",
               "E": "disk_used", "F": "disk_free_b"}
NEVER_MS = 9_999_999_998_999  # the dashboard's "no limit" / "not planned"
TIMEOUT_S = 6


def settings(lab: dict) -> dict | None:
    """The lab's `[cluster]` table, or None if it is switched off (`dashboard = ""`)."""
    c = lab.get("cluster") or {}
    return c if c.get("dashboard") else None


def _query(dashboard: str, panel: int, timeout: float) -> dict:
    base, sep, token = dashboard.split("?")[0].rstrip("/").partition("/public-dashboards/")
    if not sep:
        raise ValueError(f"not a public Grafana dashboard: {dashboard}")
    body = {"intervalMs": 15000, "maxDataPoints": 100,
            "timeRange": {"from": "now-5m", "to": "now", "timezone": "browser"}}
    req = urllib.request.Request(
        f"{base}/api/public/dashboards/{token}/panels/{panel}/query",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _rows(answer: dict, ref: str = "A") -> list[tuple[dict, float]]:
    """(labels, latest value) of every series in a panel's answer."""
    res = answer["results"].get(ref, {})
    if res.get("error"):
        raise ValueError(res["error"])
    out = []
    for f in res.get("frames", []):
        for field, values in zip(f["schema"]["fields"], f["data"]["values"]):
            if field.get("type") != "time" and values and values[-1] is not None:
                out.append((field.get("labels") or {}, values[-1]))
    return out


def _time(ms: float) -> float | None:
    return None if ms >= NEVER_MS else ms / 1000


def _job(labels: dict) -> dict:
    return {"id": labels["jobid"], "user": labels["user"], "gpus": labels.get("gpus", ""),
            "partition": labels.get("partition", "")}


def parse(answers: dict[str, dict]) -> dict:
    """Panel answers (by PANELS name) -> the overview that the CLI and dashboard show."""
    def by_type(name: str) -> dict:
        return {lb["type"]: v for lb, v in _rows(answers[name])} if name in answers else {}

    gpus = {}
    for lb, v in _rows(answers["gpus"]):
        mem = re.search(r"\((\d+) GB\)", lb.get("title", ""))
        gpus[lb["slot"]] = {
            "slot": lb["slot"], "node": lb["node"], "gpu": lb.get("gpu", ""), "type": lb["type"],
            "mem_gb": int(mem[1]) if mem else None, "state": lb["state"],
            "user": lb.get("user", ""), "busy": round(v) if v >= 0 else None,  # < 0: no reading
        }
    gpus = [gpus[k] for k in sorted(gpus)]

    free, next_free, next_node = by_type("free"), by_type("next_free"), by_type("next_node")
    types = []
    for t in sorted({*free, *(g["type"] for g in gpus)}):
        mine = [g for g in gpus if g["type"] == t]
        types.append({
            "type": t, "mem_gb": next((g["mem_gb"] for g in mine if g["mem_gb"]), None),
            "free": int(free.get(t, 0)), "total": len(mine),
            "scavenger": sum(g["state"] == "scavenger" for g in mine),
            "next_free": _time(next_free[t]) if t in next_free else None,
            "next_node": _time(next_node[t]) if t in next_node else None,
        })
    types.sort(key=lambda t: (-(t["mem_gb"] or 0), t["type"]))

    nodes: dict[str, dict] = {}
    for ref, name in NODE_FIELDS.items() if "nodes" in answers else ():
        for lb, v in _rows(answers["nodes"], ref):
            nodes.setdefault(lb["node"], {"node": lb["node"]})[name] = v

    running = [{**_job(lb), "node": lb.get("node", ""), "ends_at": _time(v)}
               for lb, v in _rows(answers["running"])]
    waiting = [{**_job(lb), "reason": lb.get("reason", ""), "starts_at": _time(v)}
               for lb, v in _rows(answers["waiting"])]
    running.sort(key=lambda j: (j["ends_at"] or float("inf"), j["id"]))
    waiting.sort(key=lambda j: (float("inf") if j["starts_at"] is None else j["starts_at"],
                                j["id"]))

    bookings: dict[tuple, dict] = {}
    for ref, name in (("A", "from"), ("B", "to")) if "bookings" in answers else ():
        for lb, v in _rows(answers["bookings"], ref):
            b = {k: lb.get(k, "") for k in ("node", "gpus", "user", "state")}
            # a node can have several bookings that differ only in labels we don't show
            key = tuple(sorted((k, x) for k, x in lb.items() if k != "__name__"))
            bookings.setdefault(key, b)[name] = _time(v)

    clears = _rows(answers["queue_clears"]) if "queue_clears" in answers else []
    return {"types": types, "gpus": gpus, "nodes": [nodes[k] for k in sorted(nodes)],
            "running": running, "waiting": waiting,
            "bookings": sorted(bookings.values(), key=lambda b: b.get("from") or 0),
            "queue_clears": _time(clears[0][1]) if clears else None}


def fetch(lab: dict, timeout: float = TIMEOUT_S) -> dict | None:
    """The cluster right now; None if switched off, {"error": ...} if it can't be read."""
    c = settings(lab)
    if not c:
        return None
    out = {"name": c.get("name", "cluster"), "dashboard": c["dashboard"]}

    def one(name: str) -> dict | Exception:
        try:
            answer = _query(c["dashboard"], PANELS[name], timeout)
            for ref in answer["results"]:
                _rows(answer, ref)
            return answer
        except Exception as e:
            return e

    with ThreadPoolExecutor(len(PANELS)) as pool:
        answers = dict(zip(PANELS, pool.map(one, PANELS)))
    failed = {k: v for k, v in answers.items() if isinstance(v, Exception)}
    for k in PANELS:
        if k in failed and k in REQUIRED:
            return {**out, "error": f"{type(failed[k]).__name__}: {failed[k]}"}
    try:
        data = parse({k: v for k, v in answers.items() if k not in failed})
    except (KeyError, TypeError, ValueError) as e:
        return {**out, "error": f"the dashboard has changed ({type(e).__name__}: {e})"}
    return {**out, "updated": time.time(), **data}


def jobs_of(data: dict, user: str) -> list[dict]:
    """The user's jobs, running ones first."""
    return [{**j, "state": s} for s in ("running", "waiting") for j in data.get(s, [])
            if j["user"] == user]


class Cache:
    """For the agent: at most one read per `max_age` seconds, and only while someone looks.
    If a read fails, the last good one is served along with the error."""

    def __init__(self, lab: dict, max_age: float = 30, read=fetch):
        self.lab, self.max_age, self.read = lab, max_age, read
        self.lock = threading.Lock()
        self.checked = float("-inf")
        self.data: dict | None = None

    def get(self) -> dict | None:
        with self.lock:
            if time.monotonic() - self.checked >= self.max_age:
                new = self.read(self.lab)
                if new and new.get("error") and self.data and "types" in self.data:
                    new = {**self.data, "error": new["error"]}
                self.data, self.checked = new, time.monotonic()
            return self.data
