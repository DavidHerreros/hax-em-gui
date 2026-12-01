"""Project notes in the GUI: the chat writes them only through remember and rewrite_notes (no path), every turn
in the project reads them as background, the user reads, edits and clears them, and a chat without a project has
none. pytest's tmp folders only."""

from __future__ import annotations

import asyncio
import os
import threading

from fastapi.testclient import TestClient

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_tools, custom_programs
from hax_gui.app import app
from test_custom_programs import _tool_call, proj  # noqa: F401

NOTES = "assistant_notes.md"


def test_the_chat_keeps_notes_through_two_tools_only(run, proj):
    out, asked = _tool_call(run, proj, "remember", {"note": "The user wants the hinge run compared at lat_dim 8."}, {})
    assert out["status"] == "noted" and asked == []
    text = (proj["dir"] / NOTES).read_text()
    assert "- 20" in text and text.rstrip().endswith("compared at lat_dim 8.")
    out, _ = _tool_call(run, proj, "rewrite_notes", {"text": "- decided: lat_dim 8"}, {})
    assert out["status"] == "rewritten" and (proj["dir"] / "assistant_notes.previous.md").read_text() == text
    out, _ = _tool_call(run, proj, "remember", {"note": "x" * 5000}, {})
    assert out["status"] == "refused" and "at most" in out["reason"]
    out, _ = _tool_call(run, proj, "remember", {"note": "hi", "path": "/tmp/elsewhere"}, {})
    assert "unknown argument" in out["error"]                             # no path can be given

    async def specs(project_id, review=None):
        from hax_assistant.interaction import ScriptedInteraction
        return {t.spec.name: t.spec for t in assistant_tools.chat_tools(
            asyncio.get_running_loop(), ScriptedInteraction({}), threading.Event(), project_id, review=review)}
    tools = run(specs(proj["id"]))
    assert set(tools["remember"].parameters["properties"]) == {"note"}
    assert set(tools["rewrite_notes"].parameters["properties"]) == {"text"}
    assert "remember" not in run(specs(proj["id"], review={"job_id": "j", "kind": "k"}))   # reviews write nothing
    none = assistant_tools.notes_tools(None)[0].fn(None, "a note")
    assert none["status"] == "no_project" and "no project" in none["reason"]
    assert custom_programs.unregistered(proj["dir"], [str(proj["dir"] / NOTES)]) == []        # project data


def test_every_turn_in_the_project_reads_them_as_background(run, proj, monkeypatch):
    seen = {}

    def stream(messages, grounded=True, run=None, allow_actions=False, interaction=None, tools=None, **kw):
        seen.update(kw)
        yield {"type": "content", "delta": "ok"}
    monkeypatch.setattr(assistant_bridge, "stream_events", stream)

    def turn():
        seen.clear()
        with TestClient(app).websocket_connect("ws://127.0.0.1/ws/assistant/chat") as ws:
            ws.send_json({"messages": [{"role": "user", "content": "hi"}], "turn": 1, "project_id": proj["id"]})
            while not ws.receive_json().get("done"):
                pass
        return seen.get("project_notes")
    assert turn() is None                                                  # no notes yet: nothing is sent
    (proj["dir"] / NOTES).write_text("# Assistant notes\n\n- 2026-12-01 10:00 — prefers CPU runs\n")
    assert "prefers CPU runs" in turn()
    from hax_gui import assistant_monitor
    got = {}
    monkeypatch.setattr(assistant_bridge, "stream_events", lambda *a, **k: got.update(k) or iter([]))
    assistant_monitor._run_review([], None, [], threading.Event(), proj["id"])     # a server-started turn
    assert "prefers CPU runs" in got["project_notes"]


def test_the_user_reads_edits_and_clears_them(client, run, proj, tmp_path):
    base = f"/api/projects/{proj['id']}/assistant-notes"
    r = run(client.get(base)).json()
    assert r["text"] == "" and r["path"].endswith(NOTES) and "sent to the model provider" in r["note"]
    assert run(client.put(base, json={"text": "# Mine\n\nedited\n"})).json()["bytes"] > 0
    assert run(client.get(base)).json()["text"] == "# Mine\n\nedited\n"
    assert run(client.post(base + "/clear")).json() == {"bytes": 0} and (proj["dir"] / NOTES).read_text() == ""
    (proj["dir"] / NOTES).unlink()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    os.symlink(victim, proj["dir"] / NOTES)                                 # a link at the fixed path
    assert run(client.get(base)).status_code == 422
    assert run(client.put(base, json={"text": "x"})).status_code == 422 and victim.read_text() == "keep me"
    assert assistant_bridge.project_notes(proj["id"]) == ""                  # and the model gets nothing
