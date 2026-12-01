"""Files attached to chat messages: the upload route (raw body, caps, sanitised names, never through a link), where
the files live (the project, or the data dir for a chat without one), how a turn resolves them from stored names,
thumbnails, the vision choice in the settings card, and that no chat tool writes or removes an attachment. Small
files in the test folders only."""

from __future__ import annotations

import asyncio
import os
import threading
from collections import namedtuple
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hax_gui import assistant as assistant_bridge
from hax_gui import assistant_attachments as files
from hax_gui import assistant_tools, custom_programs
from hax_gui import chats as chat_store
from hax_gui.app import app
from hax_gui.config import settings
from test_custom_programs import proj  # noqa: F401

pytest.importorskip("hax_assistant.attachments")


def _upload(client, run, cid, name, data=b"hello\n"):
    return run(client.post(f"/api/chats/{cid}/attachments", params={"name": name}, content=data,
                           headers={"Content-Type": "application/octet-stream"}))


@pytest.fixture
def chat(proj):
    return chat_store.manager.create(proj["id"], "files")


@pytest.fixture
def loose_chat():
    return chat_store.manager.create(None, "no project")


def test_uploads_go_to_the_chats_folder_under_sanitised_unique_names(client, run, proj, chat):
    folder = proj["dir"] / files.FOLDER / chat["id"]
    got = [_upload(client, run, chat["id"], n).json()["id"] for n in
           ("notes.txt", "notes.txt", "../../evil.txt", "/etc/passwd", "a\x00b\x1b[31m.log", "..", ".bashrc",
            "C:\\Users\\me\\plot.png", "\u202egnp.exe")]
    assert got == ["notes.txt", "notes-2.txt", "evil.txt", "passwd", "ab_31m.log", "file", "bashrc", "plot.png",
                   "gnp.exe"]
    assert sorted(os.listdir(folder)) == sorted(got)
    assert not (proj["dir"].parent / "evil.txt").exists() and (folder / "evil.txt").read_bytes() == b"hello\n"
    long = [_upload(client, run, chat["id"], "x" * 400 + ".csv").json()["id"] for _ in range(2)]
    assert long[1] == long[0][:-4 - 2] + "-2.csv" and all(len(n.encode()) == files.MAX_NAME for n in long)
    assert all(n == files.sanitize(n) for n in long)                   # so a turn finds them by these names
    r = _upload(client, run, chat["id"], "map.mrc").json()
    assert r == {"id": "map.mrc", "name": "map.mrc", "size": 6, "kind": "volume", "scripts": True}
    assert _upload(client, run, "nope", "a.txt").status_code == 404


def test_caps_on_size_count_bytes_and_free_space(client, run, chat, monkeypatch):
    monkeypatch.setattr(files, "MAX_FILE_BYTES", 64)
    r = _upload(client, run, chat["id"], "big.bin", b"\0" * 65)
    assert r.status_code == 413 and "larger than" in r.json()["detail"]
    assert not (Path(files._home(chat)) / "big.bin").exists()
    monkeypatch.setattr(files, "MAX_PER_CHAT", 2)
    assert [_upload(client, run, chat["id"], f"{k}.txt").status_code for k in range(3)] == [200, 200, 409]
    monkeypatch.setattr(files, "MAX_PER_CHAT", 10)
    monkeypatch.setattr(files, "MAX_CHAT_BYTES", 20)
    r = _upload(client, run, chat["id"], "c.txt", b"x" * 10)
    assert r.status_code == 413 and "would pass" in r.json()["detail"]
    monkeypatch.setattr(files, "MAX_CHAT_BYTES", 10**6)
    du = namedtuple("du", "total used free")
    monkeypatch.setattr(files.shutil, "disk_usage", lambda p: du(10**9, 10**9, files.MIN_FREE_BYTES))
    r = _upload(client, run, chat["id"], "d.txt")
    assert r.status_code == 507 and "nearly full" in r.json()["detail"]


def test_links_and_folders_are_never_written_through(client, run, proj, chat, tmp_path):
    folder = proj["dir"] / files.FOLDER / chat["id"]
    assert _upload(client, run, chat["id"], "first.txt").status_code == 200
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    (folder / "notes.txt").symlink_to(victim)
    (folder / "data.csv").mkdir()
    assert _upload(client, run, chat["id"], "notes.txt", b"new").json()["id"] == "notes-2.txt"
    assert _upload(client, run, chat["id"], "data.csv", b"a,b\n").json()["id"] == "data-2.csv"
    assert victim.read_text() == "keep me" and (folder / "notes-2.txt").read_bytes() == b"new"
    other = chat_store.manager.create(proj["id"], "linked")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (proj["dir"] / files.FOLDER / other["id"]).symlink_to(elsewhere)        # the chat's folder is a link
    r = _upload(client, run, other["id"], "a.txt")
    assert r.status_code == 409 and "not a folder" in r.json()["detail"] and os.listdir(elsewhere) == []


def test_a_chat_without_a_project_keeps_files_in_the_data_dir_and_scripts_cannot_use_them(client, run, proj, chat,
                                                                                         loose_chat):
    r = _upload(client, run, loose_chat["id"], "notes.txt").json()
    assert r["scripts"] is False and r["note"] == files.NO_PROJECT_NOTE
    loose = Path(settings.data_dir) / files.FOLDER / loose_chat["id"] / "notes.txt"
    assert loose.read_bytes() == b"hello\n"
    (got,) = files.resolve(loose_chat, [{"role": "user", "content": "x", "attachments": ["notes.txt"]}])
    assert got["path"] == str(loose) and got["cache"] == str(loose.parent / files.CACHE)
    _upload(client, run, chat["id"], "notes.txt")
    inside = proj["dir"] / files.FOLDER / chat["id"] / "notes.txt"
    assert custom_programs.unregistered(proj["dir"], [str(inside), str(loose)]) == [str(loose)]
    custom_programs.check_registered("builtin.metadata_sample", {"md": str(inside), "n": 1}, proj["dir"])
    with pytest.raises(custom_programs.CustomError, match="not registered data"):
        custom_programs.check_registered("builtin.metadata_sample", {"md": str(loose), "n": 1}, proj["dir"])


def test_a_turn_resolves_stored_names_only(client, run, proj, chat, monkeypatch):
    for n in ("old.txt", "plot.png", "map.mrc"):
        _upload(client, run, chat["id"], n)
    outside = proj["dir"] / "secret.txt"
    outside.write_text("secret")
    seen = {}

    def stream(messages, grounded=True, run=None, allow_actions=False, interaction=None, tools=None, **kw):
        seen.update(kw)
        yield {"type": "content", "delta": "ok"}
    monkeypatch.setattr(assistant_bridge, "stream_events", stream)

    def turn(messages):
        seen.clear()
        with TestClient(app).websocket_connect("ws://127.0.0.1/ws/assistant/chat") as ws:
            ws.send_json({"messages": messages, "turn": 1, "project_id": proj["id"], "chat_id": chat["id"]})
            while not ws.receive_json().get("done"):
                pass
        return seen.get("attachments")
    got = turn([{"role": "user", "content": "first", "attachments": [{"id": "old.txt", "name": "old.txt"}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "look", "attachments": [
                    {"id": "plot.png"}, "map.mrc", "../secret.txt", str(outside), "missing.txt"]}])
    folder = proj["dir"] / files.FOLDER / chat["id"]
    assert [(a["handle"], a["current"], a["path"]) for a in got] == [
        ("old.txt", False, str(folder / "old.txt")), ("plot.png", True, str(folder / "plot.png")),
        ("map.mrc", True, str(folder / "map.mrc"))]
    assert {a["cache"] for a in got} == {str(folder / files.CACHE)}            # where PDF text is kept
    assert _upload(client, run, chat["id"], files.CACHE).json()["id"] == "text"       # no upload takes that name
    assert got[0]["size"] == 6
    assert turn([{"role": "user", "content": "plain"}]) is None                   # an old chat: nothing is sent
    many = [{"id": f"{k}.txt"} for k in range(files.MAX_PER_MESSAGE + 3)]
    for k in range(files.MAX_PER_MESSAGE + 3):
        _upload(client, run, chat["id"], f"{k}.txt")
    assert len(turn([{"role": "user", "content": "all", "attachments": many}])) == files.MAX_PER_MESSAGE


def test_the_chat_record_keeps_references_and_old_chats_still_load(client, run, chat):
    ref = {"id": "notes.txt", "name": "notes.txt", "size": 6, "kind": "text"}
    msgs = [{"role": "user", "content": "see", "attachments": [ref]}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "an older message"}]
    r = run(client.put(f"/api/chats/{chat['id']}", json={"messages": msgs}))
    assert r.status_code == 200 and run(client.get(f"/api/chats/{chat['id']}")).json()["messages"] == msgs


def test_thumbnails_are_images_only_and_never_through_a_link(client, run, proj, chat, tmp_path):
    from io import BytesIO

    from PIL import Image
    buf = BytesIO()
    Image.new("RGB", (8, 8), (10, 200, 10)).save(buf, "PNG")
    _upload(client, run, chat["id"], "plot.png", buf.getvalue())
    _upload(client, run, chat["id"], "notes.txt")
    r = run(client.get(f"/api/chats/{chat['id']}/attachments/plot.png"))
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content == buf.getvalue()
    assert run(client.get(f"/api/chats/{chat['id']}/attachments/notes.txt")).status_code == 404
    victim = tmp_path / "victim.png"
    victim.write_bytes(buf.getvalue())
    (proj["dir"] / files.FOLDER / chat["id"] / "linked.png").symlink_to(victim)
    assert run(client.get(f"/api/chats/{chat['id']}/attachments/linked.png")).status_code == 404
    assert run(client.get(f"/api/chats/{chat['id']}/attachments/..%2Fsecret.png")).status_code == 404


def test_no_chat_tool_writes_or_removes_an_attachment(run, proj):
    from hax_assistant.agent import default_registry
    from hax_assistant.agent.builtin import attachment_tools
    from hax_assistant.interaction import ScriptedInteraction

    async def names():
        return [t.spec.name for t in assistant_tools.chat_tools(
            asyncio.get_running_loop(), ScriptedInteraction({}), threading.Event(), proj["id"])]
    gui = run(names())
    every = gui + [s.name for s in default_registry().specs()] + [t.spec.name for t in attachment_tools(True, True)]
    assert [n for n in every if "attach" in n] == ["read_attachment"]
    assert all(t.side_effect is None for t in attachment_tools(True, True))
    assert not [r for r in app.routes if "attachments" in getattr(r, "path", "")
                and {"PUT", "PATCH", "DELETE"} & set(getattr(r, "methods", ()) or ())]


def test_the_settings_card_saves_the_vision_choice_for_the_model(client, run, tmp_path, monkeypatch):
    monkeypatch.setenv("HAX_ASSISTANT_CONFIG", str(tmp_path / "assistant_cfg" / "settings.json"))
    for var in ("HAX_ASSISTANT_BACKEND", "HAX_ASSISTANT_MODEL", "HAX_ASSISTANT_VISION"):
        monkeypatch.delenv(var, raising=False)
    put = lambda body: run(client.put("/api/assistant/config", json=body))   # noqa: E731
    r = put({"backend": "ollama", "base_url": "http://127.0.0.1:9", "model": "llava:7b", "vision": "on"})
    assert r.status_code == 200, r.text
    c = r.json()
    assert c["values"]["vision"] == "on" and c["vision_models"] == {"llava:7b": "on"}
    assert c["env_vars"]["vision"] == "HAX_ASSISTANT_VISION" and c["sources"]["vision"] == "saved"
    c = put({"model": "gemma3:4b"}).json()
    assert c["values"]["vision"] == "auto" and c["vision_models"] == {"llava:7b": "on"}
    assert put({"vision": "maybe"}).status_code in (400, 422)
    put({"model": "llava:7b", "vision": "auto"})
    assert run(client.get("/api/assistant/config")).json()["vision_models"] == {}
    assistant_bridge.reset_session()
