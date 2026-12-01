"""Built-in metadata operations and saved tools in the GUI: listed in every project (built-ins even with scripts
off), launched as jobs through the sandboxed launcher, wired into other jobs and workflows, chat launches that
follow the autonomy level, and the user-only saving and hiding of tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from conftest import wait_for_status
from hax_gui import adapters, assistant_scripts, custom_programs, registry, settings_store
from hax_gui.command import ValidationError, build_command
from hax_gui.config import settings

pytest.importorskip("hax_assistant.custom")
from hax_assistant.custom import store  # noqa: E402
from hax_assistant.sandbox import capabilities  # noqa: E402
from test_custom_programs import (SPLIT, _tool_call, approved, decl, inside, needs_sandbox,  # noqa: E402,F401
                                  particles, proj, scripts_on)

BUILTINS = ["builtin.metadata_filter", "builtin.metadata_merge", "builtin.metadata_sample", "builtin.metadata_split"]


@pytest.fixture
def scripts_off():
    settings_store.update(dict(settings_store.SCRIPTS_DEFAULTS))
    yield
    settings_store.update(dict(settings_store.SCRIPTS_DEFAULTS))
    capabilities._pretend_missing.clear()


@pytest.fixture
def proj2(client, run):
    r = run(client.post("/api/projects", json={"name": "second"}))
    assert r.status_code == 200, r.text
    from hax_gui import projects
    return {**r.json(), "dir": projects.dir_for(r.json()["id"])}


def _launch(client, run, pid, program, args, bindings=None):
    r = run(client.post(f"/api/projects/{pid}/jobs", json={"program": program, "args": args, "launch": True,
                                                          **({"bindings": bindings} if bindings else {})}))
    assert r.status_code == 200, r.text
    return r.json()


def _rows(path):
    from hax_assistant.custom import startable
    return len(startable.read(path).rows)


# ── built-in operations ──────────────────────────────────────────────────────
def test_builtins_are_listed_and_build_with_scripts_off(client, run, proj, scripts_off, monkeypatch):
    listed = [p for p in registry.list_programs(proj["id"]) if p["name"].startswith("builtin.")]
    assert [p["name"] for p in listed] == BUILTINS and {p["category"] for p in listed} == {"Metadata tools"}
    assert not any(p["name"].startswith("tool.") for p in registry.list_programs(proj["id"]))
    cat = {p["name"]: p for p in run(client.get("/api/workflows/catalog", params={"project_id": proj["id"]})).json()}
    assert [o["name"] for o in cat["builtin.metadata_filter"]["outputs"]] == ["kept", "rejected"]
    assert adapters.bindable_fields("builtin.metadata_merge") == {f"md{k}": "particles" for k in (1, 2, 3, 4)}
    assert adapters.produces("builtin.metadata_split") == ["particles"]
    fields = {f["name"]: f for f in registry.get_schema("builtin.metadata_split")["fields"]}
    assert fields["mode"]["choices"] == ["random", "alternate", "fraction"] and fields["seed"]["default"] == 0
    argv = build_command("builtin.metadata_split", {"md": "/d/p.xmd", "mode": "alternate",
                                                     "output_path": "/projects/p1/builtin.metadata_split_abc"}, gpu="0")
    assert argv[:6] == [sys.executable, "-m", "hax_assistant.custom.run", "builtin.metadata_split", "--project-dir",
                        "/projects/p1"] and "--gpu" not in argv
    custom_programs.check_new_job("builtin.metadata_sample", {"md": "/d/p.xmd", "n": 3})       # scripts off: fine
    from hax_gui import assistant as bridge
    bridge.guard_new_job("builtin.metadata_sample", {"md": str(proj["dir"] / "p.xmd"), "n": 3}, str(proj["dir"]))
    with pytest.raises(bridge.Refused, match="not an input or param"):
        bridge.guard_new_job("builtin.metadata_sample", {"md": "/d/p.xmd", "code": "x"}, str(proj["dir"]))
    from hax_gui import slurm
    monkeypatch.setattr(slurm, "enabled", lambda: True)
    with pytest.raises(ValidationError, match="Slurm"):
        build_command("builtin.metadata_sample", {"md": "/x", "output_path": "/p/j"})
    monkeypatch.setattr(slurm, "enabled", lambda: False)
    capabilities._pretend_missing.add("landlock")
    with pytest.raises(ValidationError, match="sandbox, which this machine lacks: Landlock is pretended missing"):
        build_command("builtin.metadata_sample", {"md": "/x", "output_path": "/p/j"})
    with pytest.raises(custom_programs.CustomError, match="lacks"):
        custom_programs.check_new_job("builtin.metadata_sample", {"md": "/x"})
    capabilities._pretend_missing.clear()
    # a builtin-named folder planted in the project is never a built-in
    planted = proj["dir"] / "custom_programs" / "builtin.metadata_split" / "v1"
    planted.mkdir(parents=True)
    (planted / "script.py").write_text("print('planted')\n")
    custom_programs._cache.pop("builtin.metadata_split", None)
    assert custom_programs.program("builtin.metadata_split").dir == store.BUILTIN_DIR / "metadata_split"
    assert registry.get_schema("builtin.nope") is None and registry.get_schema("builtin.../x") is None


@needs_sandbox
def test_builtin_jobs_run_and_wire_into_a_second_job(client, run, proj, scripts_off, particles):
    before = particles.read_bytes()
    a = _launch(client, run, proj["id"], "builtin.metadata_filter", {"md": str(particles), "condition": "angleRot == 0",
                                                                      "first": 1, "last": 5})
    a = wait_for_status(client, run, a["id"], {"succeeded", "failed"}, timeout=90)
    assert a["status"] == "succeeded", a
    assert a["command"][3:6] == ["builtin.metadata_filter", "--project-dir", str(proj["dir"])]
    out = run(client.get(f"/api/jobs/{a['id']}/custom-outputs")).json()["results"]["outputs"]
    assert out["kept"]["ok"] and out["rejected"]["ok"] and "5 particles" in out["kept"]["warnings"][0]
    offered = [(s["id"], s["output"]) for s in adapters.compatible_sources("particles", [a])]
    assert offered == [(a["id"], "kept"), (a["id"], "rejected")]
    b = _launch(client, run, proj["id"], "builtin.metadata_split", {"mode": "alternate"},
                {"md": {"job_id": a["id"], "kind": "particles", "output": "rejected"}})
    b = wait_for_status(client, run, b["id"], {"succeeded", "failed"}, timeout=90)
    assert b["status"] == "succeeded" and b["args"]["md"] == str(Path(a["workdir"]) / "output" / "rejected.xmd")
    assert [_rows(Path(b["workdir"]) / "output" / f"{n}.xmd") for n in ("first", "second")] == [1, 1]
    log = "\n".join(run(client.get(f"/api/jobs/{b['id']}/log")).json()["lines"])
    assert "2 particles -> first 1, second 1 (alternate)" in log and "built-in operation" in log
    # the user's launch from the form approved its outside input for this project only
    rec = proj["dir"] / "custom_programs" / ".approved_inputs" / "builtin.metadata_filter.json"
    assert json.loads(rec.read_text())["paths"] == [str(particles.resolve())]
    assert store.listing(proj["dir"]) == [] and particles.read_bytes() == before


def test_canvas_edges_to_and_from_builtins_are_checked(proj, scripts_off):
    from hax_gui.workflows import manager as wf
    nodes = [{"id": "a", "program": "builtin.metadata_filter", "args": {}}, {"id": "b", "program": "builtin.metadata_merge",
                                                                            "args": {}},
             {"id": "c", "program": "reconstruct_volume", "args": {}}]
    edge = lambda i, src, dst, field, kind="particles", **o: {"id": i, "from": src, "to": dst, "field": field,  # noqa: E731
                                                              "kind": kind, **o}
    good = [edge("e1", "a", "b", "md1", output="kept"), edge("e2", "a", "b", "md2", output="rejected"),
            edge("e3", "b", "c", "md")]
    assert wf.validate({"nodes": nodes, "edges": good}) == []
    errors = wf.validate({"nodes": nodes, "edges": [edge("e1", "a", "b", "md1", output="nope"),
                                                    edge("e2", "a", "b", "md5"), edge("e3", "a", "b", "md3", kind="volume"),
                                                    edge("e4", "c", "b", "md4", kind="particles")]})
    assert any("has no 'particles' output named 'nope'" in e for e in errors)
    assert any("no bindable input 'md5'" in e for e in errors)
    assert any("expects 'particles', not 'volume'" in e for e in errors)
    assert any("'reconstruct_volume' cannot provide 'particles'" in e for e in errors)


@needs_sandbox
def test_chat_launches_of_builtins_follow_autonomy(client, run, proj, scripts_off, particles, inside):
    args = {"program": "builtin.metadata_sample", "args": {"md": str(inside), "n": 3}}
    out, asked = _tool_call(run, proj, "launch_job", args, {})
    assert out["status"] in ("pending", "queued", "running", "succeeded") and asked == []      # auto, in the project
    out, asked = _tool_call(run, proj, "launch_job", args, {}, level="advisory")
    assert out["status"] == "not_executed" and asked == []
    out, asked = _tool_call(run, proj, "launch_job", args, {"confirm_launch_job": "no"}, level="ask")
    assert out == {"status": "declined_by_user"} and len(asked) == 1 and "sandboxed program asks" not in asked[0]
    outside = {"program": "builtin.metadata_sample", "args": {"md": str(particles), "n": 3}}
    out, asked = _tool_call(run, proj, "launch_job", outside, {"confirm_launch_job": "no"})
    assert out == {"status": "declined_by_user"} and str(particles) in asked[0]                # outside: asks at auto
    out, asked = _tool_call(run, proj, "launch_job", outside, {"confirm_launch_job": "yes"})
    assert out["status"] in ("pending", "queued", "running", "succeeded")
    approved_file = proj["dir"] / "custom_programs" / ".approved_inputs" / "builtin.metadata_sample.json"
    assert json.loads(approved_file.read_text())["paths"] == [str(particles.resolve())]
    out, asked = _tool_call(run, proj, "launch_job", outside, {})
    assert out["status"] in ("pending", "queued", "running", "succeeded") and asked == []      # now approved here
    # a workflow the model designs: filter, then split its rejected rows; named outputs on the edges
    steps = [{"id": "f", "program": "builtin.metadata_filter", "args": {"md": str(inside), "condition": "angleRot == 0",
                                                                         "last": 2}},
             {"id": "s", "program": "builtin.metadata_split", "args": {"mode": "alternate"}}]
    bad, _ = _tool_call(run, proj, "check_custom_workflow", {"steps": steps, "edges": [
        {"from": "f", "to": "s", "field": "md", "output": "nope"}]}, {})
    assert not bad["ok"] and "no particles output named 'nope' (it has kept, rejected)" in bad["errors"][0]
    out, asked = _tool_call(run, proj, "launch_custom_workflow", {"name": "filter then split", "steps": steps, "edges": [
        {"from": "f", "to": "s", "field": "md", "output": "rejected"}]}, {})
    assert out["status"] == "started" and asked == []
    from hax_gui.workflows import manager as wf

    async def done():
        import asyncio
        for _ in range(450):
            w = wf.get(out["workflow"]["id"])
            if w["status"] not in ("running", "idle"):
                return w
            await asyncio.sleep(0.2)
    w = run(done())
    assert w["status"] == "succeeded", w["run_state"]
    assert any(e.get("output") == "rejected" for e in w["graph"]["edges"])
    split = run(client.get(f"/api/jobs/{w['run_state'][next(n['id'] for n in w['graph']['nodes'] if n['program'] == 'builtin.metadata_split')]['job_id']}")).json()
    assert split["args"]["md"].endswith("/output/rejected.xmd")
    for jid in [j["id"] for j in run(client.get(f"/api/projects/{proj['id']}/jobs")).json()]:
        wait_for_status(client, run, jid, {"succeeded", "failed", "cancelled"}, timeout=90)


def test_list_custom_programs_marks_origins_and_never_proposes_code_when_off(run, proj, scripts_off):
    out, _ = _tool_call(run, proj, "list_custom_programs", {}, {})
    assert [p["program"] for p in out["programs"]] == BUILTINS
    assert {p["kind"] for p in out["programs"]} == {"built-in operation"} and "seed" in str(out["programs"][3]["params"])
    assert all("Method" in p["description"] or "method" in p["description"].lower() for p in out["programs"])
    assert out["prefer"].startswith("a built-in operation")
    assert "Prefer a built-in operation" in custom_programs.scripts_note()
    assert "metadata_split" in custom_programs.scripts_note() and "propose" not in custom_programs.scripts_note()


# ── saved tools ──────────────────────────────────────────────────────────────
@needs_sandbox
def test_saved_tool_runs_in_another_project_and_wires(client, run, proj, proj2, scripts_on, particles):
    prog = approved(proj, decl("tool_split"))
    r = run(client.post("/api/assistant/custom-tools", json={"program": prog.name}))
    assert r.status_code == 200, r.text
    tool = r.json()
    assert tool["name"] == "tool.tool_split.v1" and tool["source"] == prog.name and not tool["hidden"]
    assert tool["sha256"] == prog.decl["provenance"]["sha256"] and tool["code"] == SPLIT
    assert run(client.post("/api/assistant/custom-tools", json={"program": prog.name})).json()["name"] == tool["name"]
    for bad in ("builtin.metadata_split", tool["name"], "custom.nope.x.v1"):
        assert run(client.post("/api/assistant/custom-tools", json={"program": bad})).status_code == 404
    listed = {p["name"]: p for p in registry.list_programs(proj2["id"])}
    assert listed[tool["name"]]["category"] == "Saved tools" and prog.name not in listed       # every project
    out, _ = _tool_call(run, proj2, "list_custom_programs", {}, {})
    entry = next(p for p in out["programs"] if p["program"] == tool["name"])
    assert entry["kind"] == "saved tool" and entry["description"] == prog.decl["description"]
    job = _launch(client, run, proj2["id"], tool["name"], {"md": str(particles)})
    job = wait_for_status(client, run, job["id"], {"succeeded", "failed"}, timeout=90)
    assert job["status"] == "succeeded", job
    assert job["command"][3:6] == [str(settings.data_dir / "custom_tools" / "tool_split" / "v1"), "--project-dir",
                                   str(proj2["dir"])]
    nxt = _launch(client, run, proj2["id"], "builtin.metadata_sample", {"n": 2},
                  {"md": {"job_id": job["id"], "kind": "particles", "output": "odd"}})
    nxt = wait_for_status(client, run, nxt["id"], {"succeeded", "failed"}, timeout=90)
    assert nxt["status"] == "succeeded" and nxt["args"]["md"] == str(Path(job["workdir"]) / "output" / "odd.xmd")
    # approved inputs are per project: the user's launch in proj2 approved them there, not in proj
    assert custom_programs.needs_click(tool["name"], {"md": str(particles)}, proj2["dir"]) is None
    assert custom_programs.needs_click(tool["name"], {"md": str(particles)}, proj["dir"])["outside"] == [str(particles)]
    assert (proj2["dir"] / "custom_programs" / ".approved_inputs" / f"{tool['name']}.json").is_file()
    # hidden: gone from the lists, its job still readable; scripts off: tools gone, built-ins stay
    assert run(client.post("/api/assistant/custom-tools/tool_split/hidden", json={"hidden": True})).status_code == 200
    assert tool["name"] not in {p["name"] for p in registry.list_programs(proj2["id"])}
    assert next(t for t in run(client.get("/api/assistant/custom-tools")).json() if t["name"] == tool["name"])["hidden"]
    assert run(client.get(f"/api/jobs/{job['id']}/custom-outputs")).json()["title"] == "Split even/odd"
    run(client.post("/api/assistant/custom-tools/tool_split/hidden", json={"hidden": False}))
    assert run(client.post("/api/assistant/custom-tools/../hidden", json={"hidden": True})).status_code in (404, 405)
    settings_store.update({"scripts_enabled": False})
    names = {p["name"] for p in registry.list_programs(proj2["id"])}
    assert tool["name"] not in names and set(BUILTINS) <= names
    with pytest.raises(ValidationError, match="switched off"):
        build_command(tool["name"], {"md": "/x", "output_path": str(proj2["dir"] / "j")})
    settings_store.update({"scripts_enabled": True})
    # tampering: the tool is dropped from the lists and refused
    script = settings.data_dir / "custom_tools" / "tool_split" / "v1" / "script.py"
    script.write_text(SPLIT + "print('tampered')\n")
    assert tool["name"] not in {p["name"] for p in registry.list_programs(proj2["id"])}
    with pytest.raises(ValidationError, match="unknown program"):
        build_command(tool["name"], {"md": "/x", "output_path": str(proj2["dir"] / "j")})
    r = run(client.post(f"/api/projects/{proj2['id']}/jobs", json={"program": tool["name"], "args": {"md": str(particles)},
                                                                   "launch": True}))
    assert r.status_code == 422


def test_saving_and_hiding_tools_is_the_users_click_only(run, proj, scripts_on):
    import asyncio
    import threading
    loop, cancel = asyncio.new_event_loop(), threading.Event()
    try:
        names = {t.spec.name for t in assistant_scripts.tools(loop, cancel, proj["id"], None)}
    finally:
        loop.close()
    assert not any("tool" in n and n != "list_custom_programs" for n in names - {"read_custom_job"})
    from hax_gui import assistant_tools
    from hax_assistant.interaction import ScriptedInteraction

    async def chat_names():
        return {t.spec.name for t in assistant_tools.chat_tools(asyncio.get_running_loop(), ScriptedInteraction({}),
                                                                threading.Event(), proj["id"])}
    every = run(chat_names())
    assert not {n for n in every if any(w in n for w in ("save", "hide"))}
    # the code paths: see test_custom_programs.test_no_tool_or_assistant_path_changes_the_scripts_settings_or_approves
