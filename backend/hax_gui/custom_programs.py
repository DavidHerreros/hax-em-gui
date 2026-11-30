"""A project's custom programs, as the rest of the GUI sees them.

A custom program is a script or shell command the chat model wrote and the user approved, stored in the project
(``hax_assistant.custom``) and named ``custom.<project id>.<slug>.v<N>``: a name that is unique on the server,
never changes meaning (versions are immutable) and is safe in URLs, folder names and the database. Its form
schema, its wirable inputs and outputs and its command are made here from its declaration; it runs only through
the sandboxed launcher ``python -m hax_assistant.custom.run``, on this machine.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
from pathlib import Path
from typing import Any

from . import projects, settings_store

PREFIX = "custom."
CATEGORY = "Custom"
_cache: dict[str, Any] = {}           # approved versions never change


class CustomError(ValueError):
    pass


def is_custom(name: Any) -> bool:
    return isinstance(name, str) and name.startswith(PREFIX)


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
                       "network": bool(prog.approval.get("network"))}}


def catalog(project_id: str | None) -> list[dict[str, Any]]:
    """The project's custom programs (the latest approved version of each, hidden ones left out)."""
    pkg = _pkg()
    if pkg is None or not project_id:
        return []
    try:
        folder = projects.dir_for(project_id)
    except projects.ProjectsRootUnset:
        return []
    if folder is None:
        return []
    out = []
    for prog in pkg.listing(folder):
        d = prog.decl
        out.append({"name": prog.name, "title": d["title"], "description": d["description"], "category": CATEGORY,
                    "field_count": len(d["inputs"]) + len(d["params"]) + 1, "moded": False,
                    "latents_decoder": False, "custom": True, "version": prog.version, "slug": prog.slug,
                    "outputs": [{"name": o["name"], "type": o["type"]} for o in d["outputs"]]})
    return out


def bindable(name: str) -> dict[str, str]:
    """{input: kind} for the inputs another job can feed."""
    prog = program(name)
    if prog is None:
        return {}
    wirable = set(prog_kinds())
    return {i["name"]: i["type"] for i in prog.decl["inputs"] if i["type"] in wirable}


def produces(name: str) -> list[str]:
    prog = program(name)
    return sorted({o["type"] for o in prog.decl["outputs"] if o["type"]}) if prog else []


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
    folder = Path(workdir) / pkg.OUTPUT_DIR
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


def launcher_prefix(name: str) -> list[str]:
    """The argv before the program's own flags; CustomError says why it cannot run here."""
    prog = program(name)
    if prog is None:
        raise CustomError(f"unknown or unapproved custom program '{name}'")
    s = settings_store.scripts()
    if not s["scripts_enabled"]:
        raise CustomError("custom programs are switched off (Settings → Assistant → Scripts)")
    from . import slurm
    if slurm.enabled():
        raise CustomError("custom programs run only on this machine, in its sandbox; this GUI runs its jobs "
                          "through Slurm")
    if prog.decl["needs"]["gpu"]:
        raise CustomError("this program needs a GPU, and GPU for scripts comes next: it cannot run yet")
    return ([sys.executable, "-m", "hax_assistant.custom.run", str(prog.dir)]
            + (["--network_allowed"] if s["scripts_network"] else [])
            + (["--allow_degraded"] if s["scripts_allow_degraded"] else []))


def check_new_job(name: str, args: dict[str, Any]) -> None:
    """CustomError unless ``args`` are a plain run of this approved program: its own inputs and params only (the
    job manager sets the output folder), no option-like values, and scripts are switched on."""
    prog = program(name)
    if prog is None:
        raise CustomError(f"unknown or unapproved custom program '{name}'")
    if not settings_store.scripts()["scripts_enabled"]:
        raise CustomError("custom programs are switched off (Settings → Assistant → Scripts)")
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
    return {"available": caps.available, "text": caps.describe(),
            "reason": "" if caps.available else (caps.landlock_problem or "seccomp filters are not available"),
            "missing": sandbox.missing(policy, caps) if caps.available else []}


def scripts_note() -> str:
    """What the chat model must know about custom scripts in this GUI."""
    s = settings_store.scripts()
    if not s["scripts_enabled"]:
        return ("Custom scripts are OFF in this GUI: you cannot write or run scripts or shell commands. When hax "
                "lacks something, say so and tell the user they can switch scripts on in Settings → Assistant → "
                "Scripts.")
    mode = ("one approval covers up to 3 revisions after a failed run, as long as the inputs, outputs, needs and "
            "network stay the same" if s["scripts_approval"] == "task" else "every run needs the user's click")
    return ("Custom scripts are ON: when no hax program does what is needed, propose a Python script "
            "(propose_script) or one shell command (propose_command); the user approves it on a card, then it runs "
            "in a sandbox as a job of the project and becomes a program of it, wirable to other jobs. Approval: "
            f"{mode}. Network for scripts: {'allowed when a script declares it' if s['scripts_network'] else 'off'}. "
            "No GPU for scripts yet. Never claim a script ran before its job has succeeded.")


# ── data a program was approved to read ──────────────────────────────────────
# The input paths of every run of a version the user approved (on the chat's card, by confirming a chat launch,
# or by launching it from the job form) are kept beside that version, in <version>/approved_inputs.json (paths
# resolved, never removed). A chat launch whose inputs all lie in its project or in that list, and that has no
# network, follows the autonomy level; any other needs the user's click at every level.
APPROVED_INPUTS = "approved_inputs.json"


def _values(prog, args: dict[str, Any]) -> list[str]:
    out = []
    for i in prog.decl["inputs"]:
        v = (args or {}).get(i["name"])
        out += [str(p) for p in (v if isinstance(v, list) else [v] if v not in (None, "") else [])]
    return out


def approved_inputs(prog) -> set[str]:
    try:
        with _pkg().files.open_text(prog.dir / APPROVED_INPUTS) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return set()
    return {p for p in data.get("paths", []) if isinstance(p, str)} if isinstance(data, dict) else set()


def remember_inputs(prog, args: dict[str, Any]) -> None:
    """Add the input paths of a run the user approved to its version's approved paths."""
    paths = approved_inputs(prog) | {os.path.realpath(p) for p in _values(prog, args)}
    tmp = prog.dir / f".{APPROVED_INPUTS}.{os.getpid()}.{threading.get_ident()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644)
    with os.fdopen(fd, "w") as f:
        json.dump({"paths": sorted(paths)}, f, indent=1)
    os.replace(tmp, prog.dir / APPROVED_INPUTS)


def needs_click(name: str, args: dict[str, Any], project_dir) -> dict[str, Any] | None:
    """None when a chat launch of ``name`` with ``args`` in ``project_dir`` may follow the autonomy level; else
    what makes it ask the user at every level: the network, or inputs outside the project and not approved."""
    prog = program(name)
    if prog is None or not project_dir:
        return None
    s = settings_store.scripts()
    network = bool(s["scripts_network"] and prog.approval.get("network") and prog.decl["needs"]["network"])
    project = os.path.realpath(project_dir) + os.sep
    approved = approved_inputs(prog)
    outside = [p for p in _values(prog, args)
               if not os.path.realpath(p).startswith(project) and os.path.realpath(p) not in approved]
    if not network and not outside:
        return None
    try:
        reads = _pkg().read_paths(project_dir, prog.decl, args)
    except (ValueError, OSError):
        reads = [str(project_dir), *_values(prog, args)]
    return {"network": network, "outside": outside, "reads": reads}


def click_text(check: dict[str, Any]) -> str:
    return ("\nThis custom program asks you every time it reads data you have not approved for it, or uses the "
            f"network.\nIt will read: {', '.join(check['reads'])}\nnetwork: {'on' if check['network'] else 'off'}")
