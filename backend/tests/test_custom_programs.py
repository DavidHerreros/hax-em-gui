"""Custom programs in the GUI: the scripts settings (and that no tool can change them), a stored program as a
registered program (schema, form defaults, command), wiring from its declaration and the new mask / half-map
kinds, a REAL workflow through the sandbox, the approval card per task and per execution, and refusals."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import shlex
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from conftest import wait_for_status
from hax_gui import adapters, assistant_scripts, custom_programs, registry, settings_store
from hax_gui import chats as chat_store
from hax_gui.command import ValidationError, build_command

pytest.importorskip("hax_assistant.custom")
from hax_assistant import sandbox  # noqa: E402
from hax_assistant.custom import store  # noqa: E402
from hax_assistant.sandbox import capabilities  # noqa: E402

SANDBOX = sandbox.probe().available
GPU_NEEDS = {"gpu": True, "gpu_reason": "a large 3-D FFT is too slow on the CPU"}
FAKE_GPUS = [{"index": 0, "name": "Fake GPU A", "memory_used_mb": 1000, "memory_total_mb": 8000, "utilization_pct": 0},
             {"index": 1, "name": "Fake GPU B", "memory_used_mb": 0, "memory_total_mb": 24000, "utilization_pct": 0}]
needs_sandbox = pytest.mark.skipif(not SANDBOX, reason="the sandbox is not available on this machine")
HAX_GUI = Path(__file__).resolve().parents[1] / "hax_gui"

SPLIT = textwrap.dedent('''\
    import argparse, os
    p = argparse.ArgumentParser()
    p.add_argument("--md"); p.add_argument("--output_path")
    a = p.parse_args()
    lines = open(a.md).read().splitlines()
    head = [l for l in lines if l.startswith(("data_", "loop_", "_"))]
    rows = [l for l in lines if l and not l.startswith(("data_", "loop_", "_"))]
    base = os.path.dirname(os.path.abspath(a.md))
    col = [l for l in lines if l.startswith("_")].index("_image")
    def fix(r):
        f = r.split()
        idx, stack = f[col].split("@")
        f[col] = idx + "@" + os.path.join(base, stack)
        return " ".join(f)
    for name, part in (("even", rows[0::2]), ("odd", rows[1::2])):
        with open(os.path.join(a.output_path, name + ".xmd"), "w") as fh:
            fh.write("\\n".join(head + [fix(r) for r in part]) + "\\n")
    print("rows", len(rows))
''')

STUB = r'''
import json, sys, os
from pathlib import Path
argv = sys.argv[1:]
if argv[:1] == ["--gpu"]:
    argv = argv[2:]
program, rest, args, i = argv[0], argv[1:], {}, 0
while i < len(rest):
    if i + 1 < len(rest) and not rest[i + 1].startswith("--"):
        args[rest[i][2:]], i = rest[i + 1], i + 2
    else:
        args[rest[i][2:]], i = True, i + 1
out = Path(args["output_path"])
with open(TRACE, "a") as f:
    f.write(json.dumps({"program": program, "args": args}) + "\n")
if program == "preprocess_particles":
    import numpy as np, mrcfile
    with mrcfile.new(str(out / "stack.mrcs"), overwrite=True) as m:
        m.set_data(np.zeros((10, 8, 8), np.float32))
    rows = "".join(f"{k + 1:06d}@stack.mrcs 0.0\n" for k in range(10))
    (out / "preprocessed_particles.xmd").write_text("data_\nloop_\n_image\n_angleRot\n" + rows)
elif program == "reconstruct_volume":
    assert Path(args["md"]).is_file(), args["md"]
    (out / "consensus_reconstruction.mrc").write_bytes(b"map")
'''


def decl(name="split_even_odd", **over):
    d = {"name": name, "title": "Split even/odd", "description": "Split particles into even and odd rows.",
         "kind": "script", "inputs": [{"name": "md", "type": "particles"}], "params": [],
         "outputs": [{"name": "even", "type": "particles", "path": "even.xmd"},
                     {"name": "odd", "type": "particles", "path": "odd.xmd"}]}
    d.update(over)
    return d


@pytest.fixture
def scripts_on():
    """Scripts switched on (as the user would), and back off after the test."""
    settings_store.update({"scripts_enabled": True, "scripts_network": False, "scripts_approval": "task",
                           "scripts_allow_degraded": False})
    yield
    settings_store.update(dict(settings_store.SCRIPTS_DEFAULTS))
    capabilities._pretend_missing.clear()


@pytest.fixture
def proj(client, run, project):
    r = run(client.post("/api/projects", json={"name": "custom"}))
    assert r.status_code == 200, r.text
    p = r.json()
    from hax_gui import projects
    return {**p, "dir": projects.dir_for(p["id"])}


@pytest.fixture
def stub(tmp_path, monkeypatch):
    trace = tmp_path / "trace.jsonl"
    script = tmp_path / "hax_stub.py"
    script.write_text(f"TRACE = {str(trace)!r}\n" + STUB)
    from hax_gui.config import settings
    monkeypatch.setattr(settings, "hax_cli", f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}")
    return lambda: [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []


@pytest.fixture
def particles(tmp_path):
    import mrcfile
    import numpy as np
    d = tmp_path / "data"
    d.mkdir()
    with mrcfile.new(str(d / "stack.mrcs"), overwrite=True) as m:
        m.set_data(np.zeros((7, 8, 8), np.float32))
    rows = "".join(f"{k + 1:06d}@stack.mrcs 0.0\n" for k in range(7))
    (d / "particles.xmd").write_text("data_\nloop_\n_image\n_angleRot\n" + rows)
    settings_store.update({"scripts_data_folders": [str(d.resolve())]})      # data the chat may give scripts
    yield d / "particles.xmd"
    settings_store.update({"scripts_data_folders": []})


def approved(proj, d=None, code=SPLIT, network=False, gpu=False):
    prog = store.save_version(proj["dir"], d or decl(), code, {"chat_id": "t"})
    return store.approve(prog, "test", network_allowed=network, gpu_allowed=gpu)


# ── settings ─────────────────────────────────────────────────────────────────
def test_settings_need_the_sandbox_and_an_acknowledgement(client, run, scripts_on):
    put = lambda body: run(client.put("/api/assistant/scripts", json=body))   # noqa: E731
    assert put({"enabled": False}).json()["scripts_enabled"] is False
    assert put({"network": True}).status_code == 409                          # switch scripts on first
    capabilities._pretend_missing.add("namespaces")
    r = put({"enabled": True})
    assert r.status_code == 409 and r.json()["detail"]["missing"]
    r = put({"enabled": True, "acknowledge_missing": True})
    assert r.status_code == 200 and r.json()["scripts_enabled"] and r.json()["scripts_allow_degraded"]
    capabilities._pretend_missing.clear()
    capabilities._pretend_missing.add("landlock")
    put({"enabled": False})
    r = put({"enabled": True, "acknowledge_missing": True})
    assert r.status_code == 409 and "cannot be switched on" in r.json()["detail"]
    capabilities._pretend_missing.clear()
    s = put({"enabled": True, "network": True, "approval": "execution"}).json()
    assert s["scripts_enabled"] and s["scripts_network"] and s["scripts_approval"] == "execution"
    assert "local model server" in s["network_warning"] and s["sandbox"]["text"]
    assert put({"approval": "always"}).status_code == 422
    off = put({"enabled": False}).json()
    assert not off["scripts_enabled"] and not off["scripts_network"]


def test_no_tool_or_assistant_path_changes_the_scripts_settings_or_approves():
    keys = re.compile(r"scripts_(enabled|network|approval|allow_degraded|data_folders|tidy_failed|budget_minutes|"
                      r"budget_turns)")
    for f in sorted(HAX_GUI.rglob("*.py")):
        rel = f.relative_to(HAX_GUI).as_posix()
        text = f.read_text()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update" \
                    and keys.search(ast.unparse(node)):
                assert rel == "routes/custom.py", f"{rel}: changes the scripts settings"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "decide" \
                    and "assistant_scripts" in ast.unparse(node.func):
                assert rel == "routes/custom.py", f"{rel}: approves a script"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in ("save_tool", "set_tool_hidden", "set_hidden"):
                assert rel == "routes/custom.py", f"{rel}: saves or hides a program or a tool"
    loop, cancel = asyncio.new_event_loop(), threading.Event()
    settings_store.update({"scripts_enabled": True})
    try:
        names = {t.spec.name for t in assistant_scripts.tools(loop, cancel, None, None)}
    finally:
        settings_store.update({"scripts_enabled": False})
        loop.close()
    assert names == {"propose_script", "propose_command", "accept_result", "give_up_script", "list_custom_programs",
                     "read_custom_job", "script_tasks", "inspect_data", "read_hax_source", "run_snippet",
                     "attempt_status", "keep_waiting", "stop_attempt", "check_result"}
    off = {t.spec.name for t in assistant_scripts.tools(loop, cancel, None, None)}
    assert off == {"list_custom_programs", "read_custom_job", "script_tasks"}   # off: listing only, nothing proposes code


# ── a stored program is a program ────────────────────────────────────────────
def test_schema_form_and_command(proj, scripts_on, monkeypatch):
    d = decl("shifted", inputs=[{"name": "md", "type": "particles"}, {"name": "halves", "type": "half_maps"}],
             params=[{"name": "n", "type": "integer", "default": 3}, {"name": "fast", "type": "boolean"},
                     {"name": "how", "type": "enum", "choices": ["a", "b"], "default": "b"}])
    prog = approved(proj, d)
    s = registry.get_schema(prog.name)
    fields = {f["name"]: f for f in s["fields"]}
    assert fields["md"]["widget"] == "path" and fields["halves"]["multiple"] and fields["n"]["default"] == 3
    assert fields["how"]["choices"] == ["a", "b"] and registry.output_arg(prog.name) == "output_path"
    listed = [p for p in registry.list_programs(proj["id"]) if p["name"] == prog.name]
    assert listed and listed[0]["category"] == "Custom" and prog.name not in [p["name"] for p in registry.list_programs()]
    argv = build_command(prog.name, {"md": "/d/p.xmd", "halves": ["/a.mrc", "/b.mrc"], "n": 4, "fast": True,
                                     "how": "a", "output_path": "/job"}, gpu="0")
    assert argv[:4] == [sys.executable, "-m", "hax_assistant.custom.run", str(prog.dir)] and "--gpu" not in argv
    assert argv[4:] == ["--md", "/d/p.xmd", "--halves", "/a.mrc", "/b.mrc", "--n", "4", "--fast", "--how", "a",
                        "--output_path", "/job"]
    from hax_gui import slurm
    monkeypatch.setattr(slurm, "enabled", lambda: True)
    with pytest.raises(ValidationError, match="Slurm"):
        build_command(prog.name, {"md": "/x", "output_path": "/job"})
    monkeypatch.setattr(slurm, "enabled", lambda: False)
    gpu = approved(proj, decl("on_gpu", needs=GPU_NEEDS), gpu=True)
    assert "--gpu" not in build_command(gpu.name, {"md": "/x", "output_path": "/job"})      # no pick: the CPU
    assert build_command(gpu.name, {"md": "/x", "output_path": "/job"}, gpu="0")[4:6] == ["--gpu", "0"]
    assert "--gpu" not in build_command(prog.name, {"md": "/x", "halves": ["/a", "/b"], "output_path": "/job"},
                                        gpu="0")                                           # it asked for none
    with pytest.raises(ValidationError, match="one GPU"):
        build_command(gpu.name, {"md": "/x", "output_path": "/job"}, gpu="0,1")
    settings_store.update({"scripts_enabled": False})
    with pytest.raises(ValidationError, match="switched off"):
        build_command(prog.name, {"md": "/x", "output_path": "/job"})
    assert registry.get_schema("custom.nope.x.v1") is None


def test_wiring_from_the_declaration_and_the_new_kinds(proj, tmp_path):
    d = decl("locres", inputs=[{"name": "halves", "type": "half_maps"}, {"name": "mask", "type": "mask"}],
             outputs=[{"name": "local", "type": "volume", "path": "local_resolution.mrc"}])
    prog = approved(proj, d, "print('not run here')\n")
    assert adapters.bindable_fields(prog.name) == {"halves": "half_maps", "mask": "mask"}
    assert adapters.produces(prog.name) == ["volume"] and adapters.job_produces(prog.name, {}) == ["volume"]
    for p in ("hetsiren", "zernike3deep", "modart", "volume_gray_scale_adjustment"):
        assert adapters.bindable_fields(p)["mask"] == "mask"
    assert {"mask", "half_maps"} <= set(adapters.produces("reconstruct_volume"))
    assert "half_maps" in adapters.produces("modart")
    assert "half_maps" not in adapters.job_produces("modart", {"md": "x"})
    assert "half_maps" in adapters.job_produces("modart", {"reconstruct_halves": True})
    assert adapters.job_produces("reconstruct_volume", {"write_mask": True}).count("mask") == 1
    # a finished MoDART run with halves: one wire gives both paths
    run_dir = tmp_path / "modart_run"
    run_dir.mkdir()
    for n in ("modart_first_half.mrc", "modart_second_half.mrc", "modart_map.mrc"):
        (run_dir / n).write_bytes(b"m")
    job = {"id": "m1", "program": "modart", "workdir": str(run_dir), "status": "succeeded",
           "args": {"reconstruct_halves": True}}
    pair = adapters.produce("half_maps", job, tmp_path / "consumer", "halves")
    assert pair == [str(run_dir / "modart_first_half.mrc"), str(run_dir / "modart_second_half.mrc")]
    assert [s["id"] for s in adapters.compatible_sources("half_maps", [job])] == ["m1"]
    (run_dir / "modart_second_half.mrc").rename(run_dir / "gone.mrc")
    assert adapters.compatible_sources("half_maps", [job]) == []
    assert adapters._pretty_kind("half_maps") == "half maps" and adapters._pretty_kind("mask") == "a mask"


# ── real runs in the sandbox ─────────────────────────────────────────────────
@needs_sandbox
def test_workflow_through_a_custom_program(client, run, proj, scripts_on, stub, tmp_path):
    src = tmp_path / "raw.xmd"
    src.write_text("data_\n")
    prog = approved(proj)
    graph = {"nodes": [
        {"id": "n1", "program": "preprocess_particles", "args": {"md": str(src), "sr": 2.0}, "name": "pre"},
        {"id": "n2", "program": prog.name, "args": {}, "name": "split"},
        {"id": "n3", "program": "reconstruct_volume", "args": {"sr": 2.0, "ctf_type": "None"}, "name": "rec"}],
        "edges": [{"id": "e1", "from": "n1", "to": "n2", "field": "md", "kind": "particles"},
                  {"id": "e2", "from": "n2", "to": "n3", "field": "md", "kind": "particles", "output": "odd"}]}
    r = run(client.post("/api/workflows", json={"project_id": proj["id"], "name": "wf", "graph": graph}))
    assert r.status_code == 200, r.text
    wid = r.json()["id"]
    assert run(client.post(f"/api/workflows/{wid}/run", json={})).status_code == 200

    async def settle():
        for _ in range(600):
            w = (await client.get(f"/api/workflows/{wid}")).json()
            if w["status"] not in ("running", "idle"):
                return w
            await asyncio.sleep(0.2)
        raise AssertionError(w)
    w = run(settle())
    assert w["status"] == "succeeded", w["run_state"]
    custom_job = w["run_state"]["n2"]["job_id"]
    job = run(client.get(f"/api/jobs/{custom_job}")).json()
    rec = [t for t in stub() if t["program"] == "reconstruct_volume"][0]
    assert rec["args"]["md"] == str(Path(job["workdir"]) / "output" / "odd.xmd")        # the wire's chosen output
    canvas = run(client.post(f"/api/workflows/from-project/{proj['id']}", json={})).json()["graph"]
    assert any(e.get("output") == "odd" and e["kind"] == "particles" for e in canvas["edges"])   # kept on the canvas
    entry = next(p for p in run(client.get("/api/workflows/catalog", params={"project_id": proj["id"]})).json()
                 if p["name"] == prog.name)
    assert [o["name"] for o in entry["outputs"] if o["type"] == "particles"] == ["even", "odd"]
    out = run(client.get(f"/api/jobs/{custom_job}/custom-outputs")).json()
    assert out["custom"] and out["results"]["outputs"]["even"]["ok"] and "5 particles" in \
        out["results"]["outputs"]["even"]["warnings"][0]


@needs_sandbox
def test_only_validated_outputs_are_offered(client, run, proj, scripts_on, particles):
    good = approved(proj)
    bad = approved(proj, decl("broken_split"), "import argparse, os\np = argparse.ArgumentParser()\n"
                   "p.add_argument('--md'); p.add_argument('--output_path'); a = p.parse_args()\n"
                   "open(os.path.join(a.output_path, 'even.xmd'), 'w').write('data_\\nloop_\\n_image\\n1@none.mrcs\\n')\n"
                   "open(os.path.join(a.output_path, 'odd.xmd'), 'w').write('data_\\n')\n")
    ids = []
    for prog in (good, bad):
        r = run(client.post(f"/api/projects/{proj['id']}/jobs",
                            json={"program": prog.name, "args": {"md": str(particles)}, "launch": True}))
        assert r.status_code == 200, r.text
        ids.append(r.json()["id"])
    jobs = [wait_for_status(client, run, i, {"succeeded", "failed"}, timeout=90) for i in ids]
    assert [j["status"] for j in jobs] == ["succeeded", "succeeded"]
    offered = [(s["id"], s["output"]) for s in adapters.compatible_sources("particles", jobs)]
    assert offered == [(ids[0], "even"), (ids[0], "odd")]                  # each checked output, by name
    odd = adapters.produce("particles", jobs[0], Path(jobs[0]["workdir"]), "md", output="odd")
    assert odd == str(Path(jobs[0]["workdir"]) / "output" / "odd.xmd")
    with pytest.raises(adapters.AdapterError):
        adapters.produce("particles", jobs[1], Path(jobs[1]["workdir"]), "md")
    res = run(client.get(f"/api/jobs/{ids[1]}/custom-outputs")).json()["results"]["outputs"]
    assert not res["even"]["ok"] and "not found" in res["even"]["problems"][0]


# ── the approval card ────────────────────────────────────────────────────────
def _chat():
    return chat_store.manager.create(None, "scripts")["id"]


def _card(cid):
    """The chat's live script cards (a card moved to the end leaves a stub without ``script``)."""
    return [m for m in chat_store.manager.get(cid)["messages"] if m.get("posted") == "script" and m.get("script")]


@needs_sandbox
def _attempt_failed(run, tid, n=1):
    async def wait():
        for _ in range(900):
            a = assistant_scripts.get(tid).get("attempts") or []
            if len(a) >= n and a[n - 1]["outcome"] == "failed":
                return
            await asyncio.sleep(0.1)
        raise AssertionError(assistant_scripts.get(tid))
    run(wait())


@pytest.fixture
def no_model(monkeypatch):
    """The model's revision turns are left out: the test submits the versions itself."""
    from hax_gui import assistant as bridge
    monkeypatch.setattr(bridge, "tier", lambda: "free")
    monkeypatch.setattr(assistant_scripts, "_queue_revision", lambda task: None)


def test_one_approval_covers_every_version_in_its_envelope_in_one_job(client, run, proj, scripts_on, particles,
                                                                      no_model):
    cid = _chat()
    failing = "import sys\nprint('bug')\nsys.exit(4)\n"
    out = run(assistant_scripts.propose(cid, proj["id"], decl("task_one"), failing, {"md": str(particles)}, {}))
    assert out["status"] == "awaiting_approval"
    assert not (proj["dir"] / "custom_programs" / "task_one").exists()        # nothing stored before the click
    assert len(_card(cid)) == 1 and _card(cid)[0]["script"]["status"] == "awaiting"
    tid = out["task_id"]
    run(assistant_scripts.decide(tid, "approve_run"))
    _attempt_failed(run, tid)
    job_id = assistant_scripts.get(tid)["job_id"]
    assert manager_get(job_id)["status"] == "running" and "--task_loop" in manager_get(job_id)["command"]
    again = run(assistant_scripts.propose(cid, proj["id"], decl("task_one"), SPLIT, {"md": str(particles)}, {}, tid))
    assert again["status"] == "running" and again["revision"] == 2 and again["attempt"] == 2        # no new click
    wait_for_status(client, run, job_id, {"succeeded"}, timeout=90)
    _settled(run, tid, {"succeeded"})
    task = assistant_scripts.get(tid)
    assert [p["version"] for p in task["proposals"]] == [1, 2] and task["job_id"] == job_id
    assert len(_card(cid)) == 1                                              # one live card per task
    v1 = proj["dir"] / "custom_programs" / "task_one" / "v1"
    assert (v1 / "script.py").read_text() == failing and store.load(v1).approved   # v1 kept as it was
    v2 = store.load(proj["dir"] / "custom_programs" / "task_one" / "v2")
    assert v2.approval["click"] is False and v2.approval["envelope"] == task["envelope"]


@needs_sandbox
def test_a_changed_envelope_or_per_version_approval_needs_a_click(client, run, proj, scripts_on, particles, tmp_path,
                                                                    no_model):
    cid = _chat()
    failing = "import sys\nsys.exit(4)\n"
    tid = run(assistant_scripts.propose(cid, proj["id"], decl("task_two"), failing, {"md": str(particles)}, {}))["task_id"]
    run(assistant_scripts.decide(tid, "approve_run"))
    _attempt_failed(run, tid)
    other = particles.parent / "other.xmd"                                  # another input, in registered data
    other.write_text(particles.read_text())
    moved = run(assistant_scripts.propose(cid, proj["id"], decl("task_two"), SPLIT, {"md": str(other)}, {}, tid))
    assert moved["status"] == "awaiting_approval" and f"input md (particles): {other}" in moved["said_to_user"]
    again = run(assistant_scripts.propose(cid, proj["id"], decl("task_two"), SPLIT + "#\n", {"md": str(other)}, {}, tid))
    assert again["status"] == "awaiting_approval" and again["revision"] == 3       # it replaces the waiting card
    run(assistant_scripts.decide(tid, "reject", rev=3))                     # the job ends, failed, with the reason
    t = assistant_scripts.get(tid)
    assert t["status"] == "failed" and t["message"].startswith("You rejected the change it needed (input md")
    wait_for_status(client, run, t["job_id"], {"failed"}, timeout=60)
    settings_store.update({"scripts_approval": "execution"})               # per version: every version asks
    tid2 = run(assistant_scripts.propose(cid, proj["id"], decl("task_three"), failing, {"md": str(particles)},
                                         {}))["task_id"]
    run(assistant_scripts.decide(tid2, "approve_run"))
    _attempt_failed(run, tid2)
    same = run(assistant_scripts.propose(cid, proj["id"], decl("task_three"), SPLIT, {"md": str(particles)}, {}, tid2))
    assert same["status"] == "awaiting_approval" and "approval is asked for every version" in same["said_to_user"]
    run(assistant_scripts.decide(tid2, "stop"))


def test_refusals_disabled_save_gpu_and_slurm(client, run, proj, scripts_on, particles, monkeypatch):
    cid = _chat()
    tid = run(assistant_scripts.propose(cid, proj["id"], decl("saved_only"), SPLIT, {"md": str(particles)}, {}))["task_id"]
    t = run(assistant_scripts.decide(tid, "save"))
    assert t["status"] == "saved" and t["proposals"][0]["job_id"] is None
    assert store.load(proj["dir"] / "custom_programs" / "saved_only" / "v1").approved
    gpu = run(assistant_scripts.propose(cid, proj["id"], decl("needs_gpu", needs=GPU_NEEDS), SPLIT,
                                        {"md": str(particles)}, {}))
    with pytest.raises(assistant_scripts.ScriptError, match="choose which GPU"):
        run(assistant_scripts.decide(gpu["task_id"], "approve_run"))                 # no GPU answer: refused
    from hax_gui import slurm
    monkeypatch.setattr(slurm, "enabled", lambda: True)
    s = run(assistant_scripts.propose(cid, proj["id"], decl("on_slurm"), SPLIT, {"md": str(particles)}, {}))
    t = run(assistant_scripts.decide(s["task_id"], "approve_run"))
    assert t["status"] == "failed" and "Slurm" in t["message"]
    with pytest.raises(assistant_scripts.ScriptError, match="hidden folder|does not exist"):
        run(assistant_scripts.propose(cid, proj["id"], decl("x"), SPLIT, {"md": "/nonexistent/p.xmd"}, {}))
    settings_store.update({"scripts_enabled": False})
    with pytest.raises(assistant_scripts.ScriptError, match="switched off"):
        run(assistant_scripts.propose(cid, proj["id"], decl("off"), SPLIT, {"md": str(particles)}, {}))


def test_card_and_task_routes(client, run, proj, scripts_on, particles):
    cid = _chat()
    tid = run(assistant_scripts.propose(cid, proj["id"], decl("routed"), SPLIT, {"md": str(particles)}, {}))["task_id"]
    t = run(client.get(f"/api/assistant/scripts/tasks/{tid}")).json()
    p = t["proposals"][0]
    assert t["status"] == "awaiting" and p["code"] == SPLIT and str(particles.parent) in p["reads"]
    assert p["network"] is False and p["limits"]["timeout_s"] == 3600 and t["mode"] == "task"
    assert run(client.post(f"/api/assistant/scripts/tasks/{tid}/decide", json={"choice": "nope"})).status_code == 409
    assert run(client.post(f"/api/assistant/scripts/tasks/{tid}/decide", json={"choice": "reject", "rev": 1})).json()[
        "status"] == "rejected"
    progs = run(client.get(f"/api/projects/{proj['id']}/custom-programs")).json()
    assert "routed" not in {x["slug"] for x in progs}


def test_the_model_may_run_an_approved_program_again_with_its_own_values(proj, scripts_on, particles):
    from hax_gui import assistant as bridge
    prog = approved(proj, decl("rerun_me"))
    bridge.guard_new_job(prog.name, {"md": str(particles)}, str(proj["dir"]))           # a normal launch
    for args, words in (({"md": str(particles), "output_path": "/x"}, "not an input or param"),
                        ({"md": "--evil"}, "plain value"), ({"secret": "/x"}, "not an input or param")):
        with pytest.raises(bridge.Refused, match=words):
            bridge.guard_new_job(prog.name, args, str(proj["dir"]))
    unapproved = store.save_version(proj["dir"], decl("not_yet"), SPLIT, {})
    with pytest.raises(bridge.Refused, match="unapproved"):
        bridge.guard_new_job(unapproved.name, {"md": str(particles)}, str(proj["dir"]))
    settings_store.update({"scripts_enabled": False})
    with pytest.raises(bridge.Refused, match="switched off"):
        bridge.guard_new_job(prog.name, {"md": str(particles)}, str(proj["dir"]))


# ── chat launches of an approved program: when the user must click ──────────
def _tool_call(run, proj, name, args, answers, level="auto"):
    """One tool call as the chat's tool loop makes it, at autonomy ``level``; returns (result, questions asked)."""
    from hax_assistant import autonomy
    from hax_assistant.agent import AgentContext, ToolRegistry
    from hax_assistant.interaction import ScriptedInteraction
    from hax_gui import assistant_tools
    autonomy.set_autonomy(level)
    inter, cancel = ScriptedInteraction(answers), threading.Event()

    async def go():
        reg = ToolRegistry()
        for t in assistant_tools.chat_tools(asyncio.get_running_loop(), inter, cancel, proj["id"]):
            reg.register(t)
        return await asyncio.to_thread(reg.call, name, args, AgentContext(interaction=inter, autonomy_level=level))
    try:
        return json.loads(run(go())), [q.text for q in inter.asked]
    finally:
        autonomy.set_autonomy("advisory")


@pytest.fixture
def inside(proj, particles):
    """A copy of the particles inside the project folder."""
    d = proj["dir"] / "data"
    d.mkdir(exist_ok=True)
    (d / "stack.mrcs").write_bytes((particles.parent / "stack.mrcs").read_bytes())
    (d / "particles.xmd").write_text(particles.read_text())
    return d / "particles.xmd"


@needs_sandbox
def test_chat_launches_ask_for_unapproved_data_at_every_level(client, run, proj, scripts_on, particles, inside):
    prog = approved(proj, decl("chat_runs"))
    out, asked = _tool_call(run, proj, "launch_job", {"program": prog.name, "args": {"md": str(inside)}}, {})
    assert out["status"] in ("pending", "queued", "running", "succeeded") and asked == []        # in the project: auto acts
    out, asked = _tool_call(run, proj, "launch_job", {"program": prog.name, "args": {"md": str(particles)}},
                            {"confirm_launch_job": "no"})
    assert out == {"status": "declined_by_user"} and len(asked) == 1
    assert str(particles) in asked[0] and str(particles.parent) in asked[0] and "network: off" in asked[0]
    out, asked = _tool_call(run, proj, "launch_job", {"program": prog.name, "args": {"md": str(particles)}},
                            {"confirm_launch_job": "yes"})
    assert out["status"] in ("pending", "queued", "running", "succeeded") and len(asked) == 1
    recorded = json.loads((prog.dir / custom_programs.APPROVED_INPUTS).read_text())["paths"]
    assert recorded == [str(particles.resolve())]                                    # how approval is recorded
    out, asked = _tool_call(run, proj, "launch_job", {"program": prog.name, "args": {"md": str(particles)}}, {})
    assert out["status"] in ("pending", "queued", "running", "succeeded") and asked == []        # approved data: auto acts
    for jid in [j["id"] for j in run(client.get(f"/api/projects/{proj['id']}/jobs")).json()]:
        wait_for_status(client, run, jid, {"succeeded", "failed", "cancelled"}, timeout=90)


def test_network_always_asks_and_approval_on_the_card_counts(client, run, proj, scripts_on, particles, inside):
    net = store.approve(store.save_version(proj["dir"], decl("with_net", needs={"network": True, "network_reason":
                                                                                 "fetches a map"}), SPLIT, {}),
                        "test", network_allowed=True)
    assert custom_programs.needs_click(net.name, {"md": str(inside)}, proj["dir"]) is None     # network off in Settings
    settings_store.update({"scripts_network": True})
    check = custom_programs.needs_click(net.name, {"md": str(inside)}, proj["dir"])
    assert check["network"] and check["outside"] == []                                     # network: asks anyway
    out, asked = _tool_call(run, proj, "launch_job", {"program": net.name, "args": {"md": str(inside)}}, {})
    assert out == {"status": "declined_by_user"} and "network: on" in asked[0]             # nobody to click: declined
    out, asked = _tool_call(run, proj, "launch_job", {"program": net.name, "args": {"md": str(inside)}}, {},
                            level="advisory")
    assert out["status"] == "not_executed" and asked == []                                 # advisory: a proposal
    # inputs of a run approved on the chat's card count as approved
    cid = chat_store.manager.create(None, "card")["id"]
    tid = run(assistant_scripts.propose(cid, proj["id"], decl("card_ok"), SPLIT, {"md": str(particles)}, {}))["task_id"]
    if SANDBOX:
        run(assistant_scripts.decide(tid, "approve_run"))
        name = assistant_scripts.get(tid)["proposals"][0]["program"]
        assert custom_programs.needs_click(name, {"md": str(particles)}, proj["dir"]) is None
        wait_for_status(client, run, assistant_scripts.get(tid)["proposals"][0]["job_id"], {"succeeded", "failed"}, 90)


@needs_sandbox
def test_a_designed_workflow_asks_when_a_custom_step_reads_unapproved_data(client, run, proj, scripts_on, particles):
    prog = approved(proj, decl("wf_step"))
    steps = [{"id": "s1", "program": prog.name, "args": {"md": str(particles)}}]
    out, asked = _tool_call(run, proj, "launch_custom_workflow", {"name": "split it", "steps": steps}, {})
    assert out == {"status": "declined_by_user"} and len(asked) == 1 and str(particles) in asked[0]
    out, asked = _tool_call(run, proj, "launch_custom_workflow", {"name": "split it", "steps": steps},
                            {"confirm_launch_custom_workflow": "yes"})
    assert out["status"] == "started" and len(asked) == 1
    assert custom_programs.needs_click(prog.name, {"md": str(particles)}, proj["dir"]) is None
    from hax_gui.workflows import manager as wf

    async def done():
        for _ in range(450):
            if wf.get(out["workflow"]["id"])["status"] not in ("running", "idle"):
                return
            await asyncio.sleep(0.2)
    run(done())


def test_the_model_hears_about_scripts_only_with_the_tools(monkeypatch, scripts_on):
    from hax_gui import assistant as bridge
    seen = {}

    class Session:
        tier = "guided"

        def stream_events(self, *a, **k):
            seen.update(k)
            return iter([])
    s = Session()
    monkeypatch.setattr(bridge, "_get", lambda: s)
    list(bridge.stream_events([{"role": "user", "content": "hi"}]))
    assert "script" not in seen["host_notes"].lower()
    s.tier = "free"
    list(bridge.stream_events([{"role": "user", "content": "hi"}]))
    assert "Custom scripts are ON" in seen["host_notes"]


# ── GPU: only ever the user's pick (phase 3) ─────────────────────────────────
@pytest.fixture
def fake_gpus(monkeypatch):
    from hax_gui import gpus
    monkeypatch.setattr(gpus, "list_gpus", lambda: [dict(g) for g in FAKE_GPUS])


def _settled(run, tid, statuses):
    async def wait():
        for _ in range(450):
            if assistant_scripts.get(tid)["status"] in statuses:
                return
            await asyncio.sleep(0.2)
        raise AssertionError(assistant_scripts.get(tid)["status"])
    run(wait())


@needs_sandbox
def test_the_card_needs_a_gpu_answer_and_every_attempt_keeps_it(client, run, proj, scripts_on, particles, fake_gpus,
                                                                  no_model):
    cid = _chat()
    tid = run(assistant_scripts.propose(cid, proj["id"], decl("gpu_task", needs=GPU_NEEDS), "import sys\nsys.exit(5)\n",
                                        {"md": str(particles)}, {}))["task_id"]
    t = run(client.get(f"/api/assistant/scripts/tasks/{tid}")).json()
    assert [g["index"] for g in t["gpus"]] == ["0", "1"] and "Fake GPU B" in t["gpus"][1]["label"]
    assert t["proposals"][0]["gpu_reason"].startswith("a large 3-D FFT")
    for bad in (None, "7", "0,1"):
        r = run(client.post(f"/api/assistant/scripts/tasks/{tid}/decide", json={"choice": "approve_run", "gpu": bad,
                                                                              "rev": 1}))
        assert r.status_code == 409 and "choose which GPU" in r.json()["detail"]
    t = run(client.post(f"/api/assistant/scripts/tasks/{tid}/decide", json={"choice": "approve_run", "gpu": "1",
                                                                          "rev": 1})).json()
    job = manager_get(t["job_id"])
    assert job["gpu"] == "1" and job["command"][4:6] == ["--gpu", "1"] and t["gpu"] == "1"
    _attempt_failed(run, tid)
    again = run(assistant_scripts.propose(cid, proj["id"], decl("gpu_task", needs=GPU_NEEDS), SPLIT,
                                          {"md": str(particles)}, {}, tid))
    assert again["status"] == "running" and again["attempt"] == 2                # the same job, the same GPU
    wait_for_status(client, run, job["id"], {"succeeded"}, timeout=90)
    # a CPU task's job keeps its choice: a version that now asks for a GPU still runs on the CPU there
    cpu = run(assistant_scripts.propose(cid, proj["id"], decl("cpu_first"), "import sys\nsys.exit(5)\n",
                                        {"md": str(particles)}, {}))["task_id"]
    run(assistant_scripts.decide(cpu, "approve_run"))
    _attempt_failed(run, cpu)
    added = run(assistant_scripts.propose(cid, proj["id"], decl("cpu_first", needs=GPU_NEEDS), SPLIT,
                                          {"md": str(particles)}, {}, cpu))
    cpu_job = manager_get(assistant_scripts.get(cpu)["job_id"])
    assert added["status"] == "running" and cpu_job["gpu"] is None and "--gpu" not in cpu_job["command"]
    wait_for_status(client, run, cpu_job["id"], {"succeeded"}, timeout=90)
    from hax_gui.jobs import manager
    assert "it asked for a GPU; this run has none, so it runs on the CPU" in "\n".join(manager.tail(cpu_job["id"], 80))
    fresh = run(assistant_scripts.propose(cid, proj["id"], decl("gpu_second", needs=GPU_NEEDS), SPLIT,
                                          {"md": str(particles)}, {}))["task_id"]
    t = run(assistant_scripts.decide(fresh, "approve_run", "cpu"))               # "No GPU": it runs on the CPU
    job = manager_get(t["job_id"])
    assert job["gpu"] is None and "--gpu" not in job["command"]
    wait_for_status(client, run, job["id"], {"succeeded"}, timeout=90)


def manager_get(job_id):
    from hax_gui.jobs import manager
    return manager.get(job_id)


@needs_sandbox
def test_jobs_carry_a_gpu_only_when_picked_for_a_gpu_program(client, run, proj, scripts_on, particles, stub):
    from conftest import GATE
    cpu_prog = approved(proj, decl("plain_cpu"))
    gpu_prog = approved(proj, decl("gpu_ok", needs=GPU_NEEDS), gpu=True)
    not_approved = approved(proj, decl("gpu_unapproved", needs=GPU_NEEDS), gpu=False)
    GATE.write_text("")                                     # a hax job holds GPU 0
    try:
        held = run(client.post(f"/api/projects/{proj['id']}/jobs", json={
            "program": "reconstruct_volume", "args": {"md": str(particles), "sr": 2.0, "ctf_type": "None"},
            "gpu": "0", "launch": True})).json()
        wait_for_status(client, run, held["id"], {"running"})
        post = lambda prog, gpu: run(client.post(f"/api/projects/{proj['id']}/jobs", json={   # noqa: E731
            "program": prog.name, "args": {"md": str(particles)}, "gpu": gpu, "launch": True})).json()
        plain = post(cpu_prog, "0")                         # the form's default GPU: dropped, it is a CPU program
        assert plain["gpu"] is None and plain["status"] != "queued" and "--gpu" not in plain["command"]
        ignored = post(not_approved, "0")
        assert ignored["gpu"] is None and "--gpu" not in ignored["command"]
        on_gpu = post(gpu_prog, "0")
        assert on_gpu["gpu"] == "0" and on_gpu["status"] == "queued"          # waits for GPU 0 like a hax job
        assert wait_for_status(client, run, plain["id"], {"succeeded", "failed"}, timeout=90)["status"] == "succeeded"
    finally:
        GATE.unlink(missing_ok=True)
    for j in (held, on_gpu, ignored):
        wait_for_status(client, run, j["id"], {"succeeded", "failed", "cancelled"}, timeout=90)


def _gpu_tool_call(run, proj, name, args, answers, level="auto"):
    from hax_assistant import autonomy
    from hax_assistant.agent import AgentContext, ToolRegistry
    from hax_assistant.interaction import ScriptedInteraction
    from hax_gui import assistant_tools
    autonomy.set_autonomy(level)
    inter, cancel = ScriptedInteraction(answers), threading.Event()

    async def go():
        reg = ToolRegistry()
        for t in assistant_tools.chat_tools(asyncio.get_running_loop(), inter, cancel, proj["id"]):
            reg.register(t)
        return await asyncio.to_thread(reg.call, name, args, AgentContext(interaction=inter, autonomy_level=level))
    try:
        return json.loads(run(go())), inter.asked
    finally:
        autonomy.set_autonomy("advisory")


@needs_sandbox
def test_a_chat_launch_asks_which_gpu_and_never_uses_the_models(client, run, proj, scripts_on, inside, fake_gpus):
    from hax_gui.custom_programs import NO_GPU, gpu_label, gpu_options
    gpu_prog = approved(proj, decl("chat_gpu", needs=GPU_NEEDS), gpu=True)
    cpu_prog = approved(proj, decl("chat_cpu"))
    out, asked = _gpu_tool_call(run, proj, "launch_job", {"program": cpu_prog.name, "args": {"md": str(inside)},
                                                         "gpu": "0"}, {})
    assert not asked and manager_get(out["job"]["id"])["gpu"] is None              # the model's gpu: ignored
    out, asked = _gpu_tool_call(run, proj, "launch_job", {"program": gpu_prog.name, "args": {"md": str(inside)},
                                                         "gpu": "0"}, {})
    assert out == {"status": "declined_by_user"} and asked[0].key == "custom_gpu"   # at auto too: nobody, no run
    assert asked[0].choices[-2:] == [NO_GPU, "Cancel"] and "a large 3-D FFT" in asked[0].text
    assert "memory cannot be limited" in asked[0].text
    label_b = gpu_label(gpu_options()[1])
    out, asked = _gpu_tool_call(run, proj, "launch_job", {"program": gpu_prog.name, "args": {"md": str(inside)},
                                                         "gpu": "0"}, {"custom_gpu": label_b})
    assert manager_get(out["job"]["id"])["gpu"] == "1"                              # the user's pick, not the model's
    out, _ = _gpu_tool_call(run, proj, "launch_job", {"program": gpu_prog.name, "args": {"md": str(inside)}},
                            {"custom_gpu": NO_GPU})
    assert manager_get(out["job"]["id"])["gpu"] is None
    for j in run(client.get(f"/api/projects/{proj['id']}/jobs")).json():      # the labels count running jobs
        wait_for_status(client, run, j["id"], {"succeeded", "failed", "cancelled"}, timeout=120)
    label_b = gpu_label(gpu_options()[1])
    steps = [{"id": "s1", "program": gpu_prog.name, "args": {"md": str(inside)}},
             {"id": "s2", "program": cpu_prog.name, "args": {"md": str(inside)}}]
    out, asked = _gpu_tool_call(run, proj, "launch_custom_workflow", {"name": "two", "steps": steps, "gpu": "0"},
                                {"custom_gpu": label_b})
    assert out["status"] == "started" and [q.key for q in asked] == ["custom_gpu"]
    from hax_gui.workflows import manager as wf
    nodes = {n["program"]: n["gpu"] for n in wf.get(out["workflow"]["id"])["graph"]["nodes"]}
    assert nodes == {gpu_prog.name: "1", cpu_prog.name: ""}
    for j in run(client.get(f"/api/projects/{proj['id']}/jobs")).json():
        wait_for_status(client, run, j["id"], {"succeeded", "failed", "cancelled"}, timeout=120)


def test_relaunch_of_a_gpu_program_is_the_users(run, proj, scripts_on):
    from hax_gui import watch
    gpu_prog = approved(proj, decl("relaunch_gpu", needs=GPU_NEEDS), gpu=True)
    with pytest.raises(watch.ApplyError, match="picks the GPU"):
        run(watch._relaunch({"id": "x", "workdir": str(proj["dir"]), "program": gpu_prog.name},
                            {"restart": "scratch", "changes": {}}, "auto", str(proj["dir"])))


def test_status_and_note_explain_the_gpu(client, run, scripts_on):
    s = run(client.get("/api/assistant/scripts")).json()
    assert s["sandbox"]["gpu"] and ("memory cannot be limited" in s["sandbox"]["gpu"] or "No GPU" in s["sandbox"]["gpu"])
    note = custom_programs.scripts_note()
    assert "needs.gpu_reason" in note and "never pass a gpu yourself" in note and "No GPU for scripts yet" not in note


@needs_sandbox
def test_the_network_switch_end_to_end(client, run, proj, scripts_on, particles):
    """Approved with network: the switch on reaches a server on this machine (never the internet); off, not."""
    import http.server

    class Hello(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"hello")

        def log_message(self, *a):
            pass
    server = http.server.HTTPServer(("127.0.0.1", 0), Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    code = textwrap.dedent('''\
        import argparse, os, urllib.request
        p = argparse.ArgumentParser(); p.add_argument("--md"); p.add_argument("--port"); p.add_argument("--output_path")
        a = p.parse_args()
        try:
            body = urllib.request.urlopen(f"http://127.0.0.1:{a.port}/", timeout=5).read().decode()
        except Exception as e:
            body = f"refused {type(e).__name__}"
        open(os.path.join(a.output_path, "got.txt"), "w").write(body)
        ''')
    d = decl("net_fetch", params=[{"name": "port", "type": "integer", "default": server.server_port}],
             needs={"network": True, "network_reason": "reads a page from a server on this machine"},
             outputs=[{"name": "got", "type": None, "path": "got.txt"}])
    prog = approved(proj, d, code, network=True)
    try:
        got = {}
        for switch in (True, False):
            settings_store.update({"scripts_network": switch})
            job = run(client.post(f"/api/projects/{proj['id']}/jobs", json={
                "program": prog.name, "args": {"md": str(particles)}, "launch": True})).json()
            assert ("--network_allowed" in job["command"]) is switch
            job = wait_for_status(client, run, job["id"], {"succeeded", "failed"}, timeout=90)
            got[switch] = (Path(job["workdir"]) / "output" / "got.txt").read_text()
        assert got[True] == "hello" and got[False].startswith("refused")
    finally:
        server.shutdown()
