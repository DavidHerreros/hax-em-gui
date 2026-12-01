"""Several runs attached to a chat turn: the socket resolves each (the first is the primary), bounded, older
clients' single-run payload still works, and a tool whose default is "the attached run" asks which one when
there are several."""

from __future__ import annotations

from fastapi.testclient import TestClient

from hax_gui import assistant as assistant_bridge
from hax_gui.app import app
from hax_gui.routes import assistant as chat_route


def _jobs(client, run, project, md_file, n):
    out = []
    for k in range(n):
        r = run(client.post(f"/api/projects/{project['id']}/jobs",
                            json={"program": "filter_latents", "args": {"latents": str(md_file)}, "launch": False,
                                  "name": f"run {k}"}))
        assert r.status_code == 200, r.text
        out.append(r.json()["id"])
    return out


def _turn(monkeypatch, payload):
    seen = {}

    def stream(messages, grounded=True, run=None, allow_actions=False, interaction=None, tools=None, **kw):
        seen.update(run=run, runs=kw.get("runs"), tools={t.spec.name: t for t in tools})
        if kw.get("runs"):                    # the attached run is write_report's default target
            seen["report"] = seen["tools"]["write_report"].fn(None)
        yield {"type": "content", "delta": "ok"}
    monkeypatch.setattr(assistant_bridge, "stream_events", stream)
    with TestClient(app).websocket_connect("ws://127.0.0.1/ws/assistant/chat") as ws:
        ws.send_json({"messages": [{"role": "user", "content": "compare them"}], "turn": 1, **payload})
        while not ws.receive_json().get("done"):
            pass
    return seen


def test_several_attached_runs_reach_the_session(client, run, project, md_file, monkeypatch):
    ids = _jobs(client, run, project, md_file, 3)
    seen = _turn(monkeypatch, {"run_job_ids": ids, "project_id": project["id"]})
    runs = seen["runs"]
    assert [r["job_id"] for r in runs] == ids and seen["run"] is runs[0]
    assert all(r["program"] == "filter_latents" and r["status"] == "saved" and r["label"] for r in runs)
    assert all(r["facts"].startswith("=== ALSO ATTACHED RUN: run ") for r in runs[1:])     # vs the primary
    assert seen["report"] == {"status": "not_written", "reason": f"several runs are attached ({', '.join(ids)}): "
                                                                  "say which job"}


def test_older_payloads_and_the_cap(client, run, project, md_file, monkeypatch):
    ids = _jobs(client, run, project, md_file, chat_route.MAX_ATTACHED + 2)
    seen = _turn(monkeypatch, {"run_job_id": ids[0], "extra_run_job_ids": ids[1:3]})      # an older client
    assert [r["job_id"] for r in seen["runs"]] == ids[:3]
    seen = _turn(monkeypatch, {"run_job_ids": ids + ["nope", ids[0]]})
    assert [r["job_id"] for r in seen["runs"]] == ids[:chat_route.MAX_ATTACHED]          # capped, unknown dropped
    assert not seen["runs"][chat_route.FACTS_RUNS].get("facts")                        # facts are bounded too
    seen = _turn(monkeypatch, {"run_job_ids": ids[:1]})
    assert seen["runs"] is None and seen["run"]["job_id"] == ids[0]                    # one run: as before
    seen = _turn(monkeypatch, {})
    assert seen["run"] is None and seen["runs"] is None
