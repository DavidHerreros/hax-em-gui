"""A project's custom programs, as the rest of the GUI sees them.

A custom program is a script or shell command the chat model wrote and the user approved, stored in the project
(``hax_assistant.custom``) and named ``custom.<project id>.<slug>.v<N>``: a name that is unique on the server,
never changes meaning (versions are immutable) and is safe in URLs, folder names and the database. Its form
schema, its wirable inputs and outputs and its command are made here from its declaration; it runs only through
the sandboxed launcher ``python -m hax_assistant.custom.run``, on this machine.

Two more kinds share all of this: built-in metadata operations shipped with the assistant (``builtin.<slug>``:
listed in every project, not gated by the scripts switch since no model wrote them) and saved tools, versions
the user copied to the GUI's library (``tool.<slug>.v<N>``: listed in every project while scripts are on).
"""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import threading
from pathlib import Path
from typing import Any

from . import projects, settings_store
from .config import settings

PREFIX = "custom."
BUILTIN_PREFIX, TOOL_PREFIX = "builtin.", "tool."
CATEGORY = "Custom"
BUILTIN_CATEGORY, TOOL_CATEGORY = "Metadata tools", "Saved tools"
_cache: dict[str, Any] = {}           # approved versions never change


class CustomError(ValueError):
    pass


def is_custom(name: Any) -> bool:
    """A program of the sandboxed launcher: a project's custom program, a built-in operation or a saved tool."""
    return isinstance(name, str) and name.startswith((PREFIX, BUILTIN_PREFIX, TOOL_PREFIX))


def _pkg():
    try:
        from hax_assistant import custom
    except ImportError:
        return None
    return custom


def program(name: str):
    """The approved stored version a custom program name means, or None."""
    if not is_custom(name):
        return None
    if name in _cache:
        return _cache[name]
    pkg = _pkg()
    if pkg is not None and name.startswith(BUILTIN_PREFIX):
        prog = pkg.builtin(name)
    elif pkg is not None and name.startswith(TOOL_PREFIX):
        return pkg.tool_by_name(settings.data_dir, name)          # read and checked every time: not cached
    else:
        try:
            root = settings_store.projects_root()
        except OSError:
            root = None
        prog = pkg.by_name(root, name) if pkg is not None and root is not None else None
    if prog is None or not prog.approved:
        return None
    _cache[name] = prog
    return prog


def _field(name: str, flag_type: str, help_: str, required: bool, **extra) -> dict[str, Any]:
    return {"name": name, "flags": [f"--{name}"], "flag": f"--{name}", "required": required, "help": help_,
            "default": None, "type": flag_type, **extra}


def schema(name: str) -> dict[str, Any] | None:
    """The form schema of a custom program, made from its declaration."""
    prog = program(name)
    if prog is None:
        return None
    d = prog.decl
    fields = []
    for i in d["inputs"]:
        is_dir = i["type"] == "folder" or i["type"].endswith("_model")
        extra = {"widget": "path", "path_kind": "directory" if is_dir else "file", "group": "Inputs & data",
                 "advanced": False}
        if i["type"] == "half_maps":
            extra.update(multiple=True, nargs="2")
        fields.append(_field(i["name"], "string", f"{i['help'] or i['name']} ({kind_label(i['type'])})",
                             i["required"], **extra))
    for p in d["params"]:
        extra = {"group": "General", "advanced": False, "default": p.get("default")}
        if p["type"] == "enum":
            extra["choices"] = list(p["choices"])
        fields.append(_field(p["name"], p["type"], p["help"] or p["name"], p.get("default") is None
                             and p["type"] != "boolean", **extra))
    fields.append(_field("output_path", "string", "The job folder (set by the GUI)", True, widget="path",
                         path_kind="directory", group="Inputs & data", advanced=False))
    return {"name": name, "module": "custom", "description": d["description"], "summary": d["title"],
            "title": d["title"], "fields": fields,
            "custom": {"slug": prog.slug, "version": prog.version, "kind": d["kind"], "needs": d["needs"],
                       "outputs": d["outputs"], "approved": prog.approval.get("approved"),
                       "network": bool(prog.approval.get("network")), "origin": prog.origin}}


def catalog(project_id: str | None) -> list[dict[str, Any]]:
    """The built-in operations, the saved tools (while scripts are on) and the project's custom programs (the
    latest approved version of each, hidden ones left out)."""
    pkg = _pkg()
    if pkg is None or not project_id:
        return []
    try:
        folder = projects.dir_for(project_id)
    except projects.ProjectsRootUnset:
        return []
    if folder is None:
        return []
    tools = pkg.tool_listing(settings.data_dir) if settings_store.scripts()["scripts_enabled"] else []
    out = []
    for prog, category in ([(p, BUILTIN_CATEGORY) for p in pkg.builtins()] + [(p, TOOL_CATEGORY) for p in tools]
                           + [(p, CATEGORY) for p in pkg.listing(folder)]):
        d = prog.decl
        out.append({"name": prog.name, "title": d["title"], "description": d["description"], "category": category,
                    "field_count": len(d["inputs"]) + len(d["params"]) + 1, "moded": False,
                    "latents_decoder": False, "custom": True, "version": prog.version, "slug": prog.slug,
                    "origin": prog.origin, "outputs": [{"name": o["name"], "type": o["type"]} for o in d["outputs"]]})
    return out


def bindable(name: str) -> dict[str, str]:
    """{input: kind} for the inputs another job can feed."""
    prog = program(name)
    if prog is None:
        return {}
    wirable = set(prog_kinds())
    return {i["name"]: i["type"] for i in prog.decl["inputs"] if i["type"] in wirable}


def output_names(name: str, kind: str) -> list[str]:
    prog = program(name)
    return [o["name"] for o in prog.decl["outputs"] if o["type"] == kind] if prog else []


def produces(name: str) -> list[str]:
    prog = program(name)
    return sorted({o["type"] for o in prog.decl["outputs"] if o["type"] in prog_kinds()}) if prog else []


def prog_kinds() -> tuple:
    pkg = _pkg()
    return (pkg.DATA_KINDS + pkg.MODEL_KINDS) if pkg else ()


def _regular_inside(path: Path, folder: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and os.path.realpath(path).startswith(os.path.realpath(folder) + os.sep)


def outputs_of_kind(kind: str, job: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """``[(output name, its validated files)]`` of ``job`` for ``kind``, each still regular files inside its output
    folder; [] when there is none (not run, failed, or no output of that kind passed validation)."""
    pkg = _pkg()
    workdir = job.get("workdir")
    if pkg is None or not workdir or job.get("status") not in (None, "succeeded"):
        return []
    rec = pkg.read_results(workdir)
    if not rec or rec.get("state") != "done" or rec.get("program") != job.get("program"):
        return []
    where = rec.get("output_dir", pkg.OUTPUT_DIR)     # a script task's job: the folder of its passing attempt
    if where != pkg.OUTPUT_DIR and not re.fullmatch(r"attempts/[1-9][0-9]{0,5}/" + re.escape(pkg.OUTPUT_DIR), str(where)):
        return []
    folder = Path(workdir) / where
    out = []
    for name, r in (rec.get("outputs") or {}).items():
        if isinstance(r, dict) and r.get("type") == kind and r.get("ok"):
            paths = [str(p) for p in r.get("paths") or []]
            if paths and all(_regular_inside(Path(p), folder) for p in paths):
                out.append((name, paths))
    return out


def output_paths(kind: str, job: dict[str, Any], output: str | None = None) -> list[str] | None:
    """The files of ``job``'s output ``output`` (default: its first) of ``kind`` that passed validation."""
    hits = [p for n, p in outputs_of_kind(kind, job) if output in (None, n)]
    return hits[0] if hits else None


def gpu_wanted(name: str) -> bool:
    """The program declared a GPU and the user approved it with that request."""
    prog = program(name)
    return bool(prog and prog.decl["needs"]["gpu"] and prog.approval.get("gpu"))


def job_gpu(name: str, gpu: Any) -> str | None:
    """The GPU a job of this custom program carries: the one the user picked, for a program declared and
    approved for a GPU; None (the CPU) for anything else, whatever was passed."""
    if not gpu_wanted(name) or gpu in (None, "", "cpu"):
        return None
    if not re.fullmatch(r"\d+", str(gpu)):
        raise CustomError(f"a custom program runs on one GPU, given by its index, not {gpu!r}")
    return str(gpu)


def gpu_options() -> list[dict[str, Any]]:
    """The GPUs a user can give a script: index, name, free memory and the GUI jobs running or queued on it."""
    from . import gpus
    from .jobs import ACTIVE, manager
    busy: dict[str, int] = {}
    for j in manager.list(limit=1_000_000):
        if j["status"] in ACTIVE | {"queued"} and j.get("gpu"):
            busy[str(j["gpu"])] = busy.get(str(j["gpu"]), 0) + 1
    out = []
    for g in gpus.list_gpus():
        free = None if g.get("memory_total_mb") is None else g["memory_total_mb"] - (g.get("memory_used_mb") or 0)
        out.append({"index": str(g["index"]), "name": g.get("name") or "GPU", "free_mb": free,
                    "jobs": busy.get(str(g["index"]), 0)})
    return out


def gpu_label(g: dict[str, Any]) -> str:
    free = f"{g['free_mb'] / 1024:.1f} GB free" if g.get("free_mb") is not None else "free memory unknown"
    return f"GPU {g['index']} · {g['name']} · {free} · {g['jobs']} GUI job(s) on it"


def _usable(name: str):
    """The program, if it may run now: scripts on (a built-in needs only the sandbox); CustomError otherwise."""
    prog = program(name)
    if prog is None:
        raise CustomError(f"unknown or unapproved custom program '{name}'")
    if prog.origin == "builtin":
        sb = sandbox_status()
        if not sb["available"]:
            raise CustomError(f"built-in operations run only in the sandbox, which this machine lacks: {sb['reason']}")
    elif not settings_store.scripts()["scripts_enabled"]:
        raise CustomError("custom programs are switched off (Settings → Assistant → Scripts)")
    return prog


_LOOP_LAUNCH: set[str] = set()      # versions being launched as a script task's one job (assistant_scripts)
_REVIEW_LAUNCH: set[str] = set()    # ... whose passing attempt waits for a review (--task-review)


def loop_launch(name: str, on: bool, review: bool = False) -> None:
    """Mark ``name`` as launched for a script task's job: its launcher supervises attempts (--task_loop), and with
    ``review`` a passing attempt waits for the model's (or the user's) accept before the job ends."""
    (_LOOP_LAUNCH.add if on else _LOOP_LAUNCH.discard)(name)
    (_REVIEW_LAUNCH.add if on and review else _REVIEW_LAUNCH.discard)(name)


def launcher_prefix(name: str, gpu: Any = None, job_dir: Any = None) -> list[str]:
    """The argv before the program's own flags (``--gpu`` only for the GPU the user picked, see job_gpu);
    CustomError says why it cannot run here. A built-in or a saved tool is told its project: the job folder's."""
    prog = _usable(name)
    s = settings_store.scripts()
    from . import slurm
    if slurm.enabled():
        raise CustomError("custom programs run only on this machine, in its sandbox; this GUI runs its jobs "
                          "through Slurm")
    chosen = job_gpu(name, gpu)
    ref = name if prog.origin == "builtin" else str(prog.dir)
    if prog.origin != "project" and not job_dir:
        raise CustomError(f"{name} needs the job folder to know its project")
    return ([sys.executable, "-m", "hax_assistant.custom.run", ref]
            + (["--project-dir", str(Path(str(job_dir)).parent)] if prog.origin != "project" else [])
            + (["--network_allowed"] if s["scripts_network"] else [])
            + (["--allow_degraded"] if s["scripts_allow_degraded"] else [])
            + (["--gpu", chosen] if chosen is not None else [])
            + (["--task_loop", "--wait_s", str(_loop_wait())] if name in _LOOP_LAUNCH else [])
            + (["--task-review"] if name in _REVIEW_LAUNCH else []))


def _loop_wait() -> int:
    from . import assistant_script_loop
    return assistant_script_loop.JOB_WAIT_S


def check_new_job(name: str, args: dict[str, Any]) -> None:
    """CustomError unless ``args`` are a plain run of this approved program: its own inputs and params only (the
    job manager sets the output folder), no option-like values, and scripts are switched on."""
    prog = _usable(name)
    own = {i["name"] for i in prog.decl["inputs"]} | {p["name"] for p in prog.decl["params"]}
    bad = [k for k, v in (args or {}).items() if k not in own
           or any(str(x).lstrip().startswith("-") and not _number(x) for x in (v if isinstance(v, list) else [v]))]
    if bad:
        raise CustomError(f"not an input or param of {prog.decl['title']} with a plain value: {', '.join(map(str, bad))}")


def _number(x: Any) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


KIND_LABELS = {"particles": "particles", "volume": "a volume", "mask": "a mask", "half_maps": "half maps",
               "latents": "latents", "file": "a file", "folder": "a folder"}


def kind_label(kind: str | None) -> str:
    if kind is None:
        return "a file"
    return KIND_LABELS.get(kind, "a saved network" if kind.endswith("_model") else kind)


def sandbox_status() -> dict[str, Any]:
    """What this machine's sandbox can enforce, and what a script would lack here."""
    try:
        from hax_assistant import sandbox
    except ImportError:
        return {"available": False, "reason": "the assistant package is not installed", "text": "", "missing": []}
    caps = sandbox.probe()
    policy = sandbox.Policy(read=[], write="/nonexistent")
    if not caps.gpu_devices:
        gpu = "No GPU device was found here: scripts run on the CPU."
    else:
        shared = " (every GPU of this machine; only CUDA_VISIBLE_DEVICES keeps it on the one you pick)" \
            if "/dev/dxg" in caps.gpu_devices else ""
        gpu = (f"A script you give a GPU reaches {', '.join(caps.gpu_devices)}{shared}"
               + (f" and the libraries in {', '.join(caps.gpu_libraries)}" if caps.gpu_libraries else "")
               + "; its GPU memory cannot be limited. You choose whether it gets one, and which, for each run.")
    return {"available": caps.available, "text": caps.describe(), "gpu": gpu,
            "reason": "" if caps.available else (caps.landlock_problem or "seccomp filters are not available"),
            "missing": sandbox.missing(policy, caps) if caps.available else []}


BUILTIN_NOTE = ("Built-in metadata operations (builtin.metadata_split, _filter, _sample, _merge; see "
                "list_custom_programs) split, filter, sample and merge particle sets: launch them with launch_job or "
                "as workflow steps, like hax programs. Prefer a built-in operation, then a saved tool (tool.*), then a "
                "new script. A run that has only started or is running has not worked yet: report a run as working "
                "only when a tool result says status succeeded, and when it says still_running, say that its result "
                "will come as a later message. A script, built-in or saved tool may only be given the project's data "
                "as inputs: files "
                "in the project, data its jobs already use, and folders the user added in Settings → Assistant → "
                "Scripts; any other path is refused, so ask the user to add its folder there.")


def scripts_note() -> str:
    """What the chat model must know about custom scripts in this GUI."""
    s = settings_store.scripts()
    if not s["scripts_enabled"]:
        return ("Custom scripts are OFF in this GUI: you cannot write or run scripts or shell commands. When hax "
                "lacks something, say so and tell the user they can switch scripts on in Settings → Assistant → "
                "Scripts. " + BUILTIN_NOTE.replace(", then a saved tool (tool.*), then a new script", ""))
    mode = (f"every version inside it runs at once in the task's one job (budget: {s['scripts_budget_minutes']} "
            f"minutes of run time and {s['scripts_budget_turns']} revisions); a change of the envelope waits for a "
            "click" if s["scripts_approval"] == "task" else
            "every version waits for the user's click (snippets are off in this mode)")
    try:
        from hax_assistant.custom.workbench import sandbox_packages
        packages = sandbox_packages()
    except Exception:  # noqa: BLE001 - the list is a help, not a gate
        packages = "numpy, scipy, mrcfile, matplotlib, jax"
    return (BUILTIN_NOTE + " Custom scripts are ON: when no hax program does it, work like a developer and show each "
            "step. 1) Look first: inspect_data on the inputs; read_hax_source when the script must reproduce or reuse "
            "what hax computes. 2) Propose the task (propose_script) with each output's expect, the results the request "
            "implies (one mask per decoded state: a folder output with files_as the states input, each a mask with "
            "their box), its acceptance points (how the user would judge the result, one per deliverable; and "
            "reproduces when it recomputes a number a hax run reports), and a short plan; the code can come after "
            "approval. When an expectation turns out wrong (the data contradicts it), tell the user with the numbers "
            "and submit the corrected expectation, which waits for one click. The user's click approves the envelope: "
            f"{mode}. Give needs.expected_s (your estimate of one run, in seconds) and make anything that runs longer "
            "than a few seconds print progress lines. 3) After approval try the uncertain parts with run_snippet (its "
            "scratch folder), then submit the whole script. 4) "
            "Review the result with evidence: check_result each acceptance point citing what you looked at, then "
            "accept_result; when hax already reported a number the script recomputes (a global FSC, say), compare "
            "with it first and read the hax source or the run's files to resolve a mismatch. Never state a cause you "
            "have not tested when a snippet can test it, and never quote a "
            "number you did not read from a tool result this turn; if it cannot work, give_up_script with the reason. "
            f"The sandbox's Python has {packages}. Network for scripts: "
            f"{'allowed when a script declares it' if s['scripts_network'] else 'off'}. A GPU only when the CPU would "
            "be impractical (needs.gpu with needs.gpu_reason); the user decides whether it gets one (never pass a gpu "
            "yourself for a custom program), so it should work on the CPU too. "
            "Never claim a GPU was granted, or that a script ran, before its job says so.")


# ── data a program was approved to read ──────────────────────────────────────
# The input paths of every run of a version the user approved (on the chat's card, by confirming a chat launch,
# or by launching it from the job form) are kept beside that version, in <version>/approved_inputs.json (paths
# resolved, never removed). A chat launch whose inputs all lie in its project or in that list, and that has no
# network, follows the autonomy level; any other needs the user's click at every level. A built-in or a saved
# tool serves every project, so its list is the project's own:
# <project>/custom_programs/.approved_inputs/<program name>.json (no job can write there).
APPROVED_INPUTS = "approved_inputs.json"
SHARED_APPROVED = ".approved_inputs"


def _values(prog, args: dict[str, Any]) -> list[str]:
    out = []
    for i in prog.decl["inputs"]:
        v = (args or {}).get(i["name"])
        out += [str(p) for p in (v if isinstance(v, list) else [v] if v not in (None, "") else [])]
    return out


def _approved_file(prog, project_dir) -> Path | None:
    if prog.origin == "project":
        return prog.dir / APPROVED_INPUTS
    return Path(project_dir) / _pkg().store.ROOT / SHARED_APPROVED / f"{prog.name}.json" if project_dir else None


def approved_inputs(prog, project_dir=None) -> set[str]:
    path = _approved_file(prog, project_dir)
    if path is None:
        return set()
    try:
        with _pkg().files.open_text(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return set()
    return {p for p in data.get("paths", []) if isinstance(p, str)} if isinstance(data, dict) else set()


def remember_inputs(prog, args: dict[str, Any], project_dir=None) -> None:
    """Add the input paths of a run the user approved to its version's approved paths (a built-in's or a saved
    tool's: to that project's list for it)."""
    path = _approved_file(prog, project_dir)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    paths = approved_inputs(prog, project_dir) | {os.path.realpath(p) for p in _values(prog, args)}
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    with os.fdopen(fd, "w") as f:
        json.dump({"paths": sorted(paths)}, f, indent=1)
    os.replace(tmp, path)


def needs_click(name: str, args: dict[str, Any], project_dir) -> dict[str, Any] | None:
    """None when a chat launch of ``name`` with ``args`` in ``project_dir`` may follow the autonomy level; else
    what makes it ask the user at every level: the network, or inputs outside the project and not approved."""
    prog = program(name)
    if prog is None or not project_dir:
        return None
    s = settings_store.scripts()
    network = bool(s["scripts_network"] and prog.approval.get("network") and prog.decl["needs"]["network"])
    gpu = gpu_wanted(name)                      # which GPU, if any, is always the user's choice
    project = os.path.realpath(project_dir) + os.sep
    approved = approved_inputs(prog, project_dir)
    outside = [p for p in _values(prog, args)
               if not os.path.realpath(p).startswith(project) and os.path.realpath(p) not in approved]
    if not network and not outside and not gpu:
        return None
    try:
        reads = _pkg().read_paths(project_dir, prog.decl, args)
    except (ValueError, OSError):
        reads = [str(project_dir), *_values(prog, args)]
    return {"network": network, "outside": outside, "reads": reads, "gpu": gpu,
            "gpu_reason": prog.decl["needs"].get("gpu_reason", "")}


# ── data the chat model may give a sandboxed program ─────────────────────────
# An input path the MODEL gives a custom, built-in or saved-tool program must be registered data of its project:
# inside the project folder; a path its jobs already take as a path argument (a file registers itself only, a
# folder its contents, particle metadata also the folders of the image stacks it references); or inside a folder
# the user added in Settings → Assistant → Scripts. Paths are compared resolved, so a link cannot bring another
# one in. The user's own launches are not checked: what they use becomes data the project's jobs use.
NOT_REGISTERED = ("{path} is not registered data of this project: scripts may read the project, data its jobs "
                  "already use, and folders the user added in Settings → Assistant → Scripts. Ask the user to add "
                  "its folder there.")
_stack_folders_cache: dict[tuple, list] = {}


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _stack_folders(md: str) -> list[str]:
    """The image folders of a particle metadata file, read once per version of the file."""
    try:
        st = os.stat(md)
    except OSError:
        return []
    key = (md, st.st_mtime_ns, st.st_size)
    if key not in _stack_folders_cache:
        try:
            _stack_folders_cache[key] = _pkg().metadata.stack_folders(md)
        except (OSError, UnicodeError, ValueError):
            _stack_folders_cache[key] = []
    return _stack_folders_cache[key]


def job_paths(project_id: str) -> tuple[set, set]:
    """(files, folders) the project's jobs take as path arguments, resolved and existing."""
    from . import registry
    from .jobs import manager
    raw, fields = set(), {}
    for job in manager.list_for_project(project_id):
        prog = job.get("program")
        if prog not in fields:     # its own run folder is in the project anyway
            schema = registry.get_schema(prog) if isinstance(prog, str) else None
            out = registry.output_arg(prog) if schema else None
            fields[prog] = [f["name"] for f in (schema or {}).get("fields", [])
                            if (f.get("widget") == "path" or f.get("path_kind")) and f["name"] != out]
        for name in fields[prog]:
            v = (job.get("args") or {}).get(name)
            raw.update(p for p in (v if isinstance(v, list) else [v]) if isinstance(p, str) and os.path.isabs(p))
    files, folders = set(), set()
    for real in {os.path.realpath(p) for p in raw}:
        (folders if os.path.isdir(real) else files if os.path.isfile(real) else set()).add(real)
    return files, folders


def _project_folder(project_dir) -> str | None:
    """``project_dir`` resolved, when it is a project's folder (not, say, the projects root)."""
    if not project_dir:
        return None
    try:
        folder = projects.dir_for(Path(project_dir).name)
    except projects.ProjectsRootUnset:
        return None
    real = os.path.realpath(project_dir)
    return real if folder is not None and os.path.realpath(folder) == real else None


def unregistered(project_dir, paths: list) -> list[str]:
    """The ``paths`` that are not registered data of the project in ``project_dir`` (None, or a folder that is not
    a project, as for a workflow into a new project: only the Settings folders count)."""
    project = _project_folder(project_dir)
    real = {p: os.path.realpath(p) if isinstance(p, str) and os.path.isabs(p) else None for p in paths}
    folders = ([project] if project else []) + settings_store.scripts()["scripts_data_folders"]
    left = [p for p in paths if real[p] is None or not any(_inside(real[p], f) for f in folders)]
    if not left or project is None:
        return left
    files, dirs = job_paths(Path(project).name)
    left = [p for p in left if real[p] is None or not (real[p] in files or any(_inside(real[p], d) for d in dirs))]
    if left:
        stacks = {f for md in files if md.lower().endswith(_pkg().metadata.SUFFIXES) for f in _stack_folders(md)}
        left = [p for p in left if real[p] is None or not any(_inside(real[p], f) for f in stacks)]
    return left


def check_registered(name: str, args: dict[str, Any], project_dir) -> None:
    """CustomError naming an input of ``name`` in ``args`` that is not registered data of the project."""
    prog = program(name)
    bad = unregistered(project_dir, _values(prog, args)) if prog is not None else []
    if bad:
        raise CustomError(NOT_REGISTERED.format(path=bad[0]))


def data_folder(path: Any) -> str:
    """``path`` resolved, if the user may add it as a data folder scripts may read; CustomError otherwise."""
    if not isinstance(path, str) or "\0" in path or not os.path.isabs(path.strip()):
        raise CustomError("give the absolute path of a folder")
    real = os.path.realpath(path.strip())
    home = os.path.realpath(os.path.expanduser("~"))
    from hax_assistant.custom import access
    from hax_assistant.sandbox.policy import too_broad
    if real == "/" or _inside(home, real) or too_broad(real):
        raise CustomError(f"{real} is / or holds a home folder: add the folder that holds the data")
    if access._hidden_in_home(real):
        raise CustomError(f"{real} is a hidden folder of your home (keys and settings live there)")
    if not os.path.isdir(real):
        raise CustomError(f"{real} is not an existing folder")
    return real


def click_text(check: dict[str, Any]) -> str:
    return ("\nThis sandboxed program asks you every time it reads data you have not approved for it, uses the "
            f"network or may use a GPU.\nIt will read: {', '.join(check['reads'])}\nnetwork: "
            f"{'on' if check['network'] else 'off'}"
            + (f"\nIt asks for a GPU: {check['gpu_reason']} Choose which GPU, or none (it runs on the CPU); its GPU "
               "memory cannot be limited." if check.get("gpu") else ""))


NO_GPU = "No GPU (run on the CPU)"


def ask_gpu(interaction, title: str, check: dict[str, Any]) -> str | None:
    """The user's answer to "which GPU may it use?": an index, None for the CPU; Cancelled when they decline.
    There is no default: with one GPU the choice is still that GPU or the CPU."""
    from hax_assistant.interaction import Cancelled, Question
    opts = {gpu_label(g): g["index"] for g in gpu_options()}
    answer = interaction.ask(Question("custom_gpu", f"{title}{click_text(check)}\nWhich GPU may it use?",
                                      kind="choice", choices=[*opts, NO_GPU, "Cancel"]))
    if answer == "Cancel":
        raise Cancelled()
    return opts.get(answer)
