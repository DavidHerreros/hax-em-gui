"""Removing the FAILED attempts of a custom script task: the one deletion on an assistant path, which the user
approved for this case only.

Fixed code decides what goes, from the server's own records: the task (assistant_scripts), the job rows and the
run folders. Nothing from the model reaches it: no tool, argument, message or setting; it takes a task id and who
asked (the task's own success, or the user's click on its card). A job is removed through the job manager's own
``delete`` (the user's Delete button) only when every check in ``_check`` holds, read again right before the
removal; otherwise it is left and the reason is kept on the card. Before a removal its log tail and facts are kept
in the task. The stored program versions are never touched.
"""

from __future__ import annotations

import logging
import os
import stat
from typing import Any

from . import assistant as assistant_bridge
from . import assistant_scripts, projects
from .jobs import ACTIVE, manager

TAIL_BYTES = 4000
MAX_ENTRIES = 200_000          # a folder holding more is not walked through, so it is left
log = logging.getLogger(__name__)


class Keep(Exception):
    """The job is left: the message says why."""


def _walk_plain(folder: str, dev: int) -> None:
    """Keep unless ``folder`` holds only regular files and folders on its own device (nothing followed)."""
    stack, seen = [folder], 0
    while stack:
        with os.scandir(stack.pop()) as it:
            for e in it:
                seen += 1
                if seen > MAX_ENTRIES:
                    raise Keep(f"it holds more than {MAX_ENTRIES} entries")
                st = e.stat(follow_symlinks=False)
                if stat.S_ISDIR(st.st_mode):
                    if st.st_dev != dev:
                        raise Keep(f"{e.path} is on another device")
                    stack.append(e.path)
                elif not stat.S_ISREG(st.st_mode):
                    raise Keep(f"it holds a link or special file ({e.path})")


def _in_saved_workflow(job_id: str) -> str | None:
    """The name of a saved workflow that has the job as a node (the project's live canvas, which mirrors every
    job of the project and is pruned like for the user's Delete, does not count)."""
    from .workflows import manager as wf_manager
    for wf in wf_manager.list():
        if wf.get("kind") == "project":
            continue
        nodes = (wf.get("graph") or {}).get("nodes") or []
        state = wf.get("run_state") or {}
        if any(n.get("job_id") == job_id for n in nodes) or any((s or {}).get("job_id") == job_id
                                                                 for s in state.values()):
            return wf.get("name") or wf["id"]
    return None


def _check(task: dict[str, Any], prop: dict[str, Any], project: str) -> dict[str, Any]:
    """The job row of the attempt ``prop`` if it may be removed; Keep(reason) otherwise. In this order:"""
    job_id, program = prop.get("job_id"), prop.get("program")
    # 1. the attempt is this task's own, and its job ran the program the task recorded for it
    job = manager.get(job_id) if isinstance(job_id, str) else None
    if job is None:
        raise Keep("the job no longer exists")
    if not program or job.get("program") != program:
        raise Keep("its program is not the one this task ran")
    # 2. same project, and failed (not stopped, active, queued or succeeded)
    if job.get("project_id") != task.get("project_id"):
        raise Keep("it belongs to another project")
    if job.get("status") != "failed":
        raise Keep(f"its status is {job.get('status')}, not failed")
    # 3. a custom program of this very project (never a built-in, a saved tool or a hax program)
    custom, _ = assistant_scripts._pkg()
    parsed = custom.parse_name(program)
    if parsed is None or parsed[0] != task.get("project_id"):
        raise Keep("it is not a custom program of this project")
    # 4. its run folder: the per-run folder of this job, directly in the project, reached without links
    workdir = job.get("workdir")
    if not isinstance(workdir, str) or not os.path.isabs(workdir):
        raise Keep("its run folder is not an absolute path")
    if os.path.realpath(workdir) != os.path.abspath(workdir):
        raise Keep("its run folder is reached through a link")
    try:
        st, pst = os.lstat(workdir), os.lstat(project)
    except OSError as e:
        raise Keep(f"its run folder cannot be read ({e.strerror})") from None
    if not stat.S_ISDIR(st.st_mode):
        raise Keep("its run folder is not a folder")
    if os.path.dirname(os.path.abspath(workdir)) != project:
        raise Keep("its run folder is not directly in the project folder")
    if os.path.basename(workdir) != f"{program}_{job_id}":
        raise Keep("its run folder is not named after the job")
    if st.st_dev != pst.st_dev or os.path.ismount(workdir):
        raise Keep("its run folder is on another device")
    # 5. nothing depends on it: no job bound to it, no argument naming its folder, no saved workflow node
    if manager.dependents(job_id):
        raise Keep("another job uses its outputs")
    inside = workdir.rstrip(os.sep) + os.sep
    for other in manager.list_for_project(task["project_id"]):
        if other["id"] != job_id and any(isinstance(v, str) and (v == workdir or v.startswith(inside))
                                         for a in (other.get("args") or {}).values()
                                         for v in (a if isinstance(a, list) else [a])):
            raise Keep(f"the job {other['id']} reads a file of it")
    wf = _in_saved_workflow(job_id)
    if wf:
        raise Keep(f"it is a step of the workflow “{wf}”")
    # 6. it holds only regular files and folders
    try:
        _walk_plain(workdir, st.st_dev)
    except OSError as e:
        raise Keep(f"its run folder cannot be walked through ({e.strerror})") from None
    return job


def _remove(task_id: str, by: str) -> dict[str, Any]:
    """Remove the failed attempts of ``task_id`` that pass every check; the only deleting call of the assistant."""
    from .labels import manager as label_manager
    from .workflows import manager as wf_manager
    task = assistant_scripts.get(task_id)
    if task is None:
        return {"removed": [], "kept": {}, "refused": "no such task"}
    jobs = [manager.get(p["job_id"]) for p in task["proposals"] if p.get("job_id")]
    if task.get("status") == "running" or any(j and j["status"] in ACTIVE for j in jobs):
        return {"removed": [], "kept": {}, "refused": "a run of this task is still active"}
    folder = projects.dir_for(task.get("project_id") or "")
    if folder is None:
        return {"removed": [], "kept": {}, "refused": "its project no longer exists"}
    project = os.path.realpath(folder)
    assistant_bridge.ensure_workspace()
    done = task.get("tidy") or {}
    removed, kept = [], {}
    for prop in task["proposals"]:
        jid = prop.get("job_id")
        if not jid or (done.get(jid) or {}).get("removed") or prop.get("run") == "succeeded":
            continue
        try:
            job = _check(task, prop, project)
        except Keep as e:
            if (manager.get(jid) or {}).get("status") not in (None, "succeeded"):     # listed on the card
                kept[jid] = str(e)
                _record(task_id, jid, {**done.get(jid, {}), "attempt": prop.get("attempt"), "removed": False,
                                       "kept": str(e)})
                _audit(project, task_id, jid, by, "kept", str(e))
            continue
        rec = {"removed": False, "attempt": prop.get("attempt"), "program": job["program"],
               "version": prop.get("version"), "finished": job.get("finished_at"), "by": by,
               "log": assistant_scripts.log_tail(job)[-TAIL_BYTES:]}
        _record(task_id, jid, rec)                      # kept before anything is removed
        why = None
        with manager._db.transaction():                 # nothing else touches the jobs table meanwhile
            again = manager.get(jid)
            if again is None or any(again.get(k) != job.get(k) for k in ("status", "workdir", "program", "project_id")):
                why = "it changed while being checked"
            else:
                try:
                    manager.delete(jid)
                except Exception as e:  # noqa: BLE001 - left as it was, and said so
                    why = f"it could not be removed ({e})"
        if why:
            kept[jid] = why
            _record(task_id, jid, {**rec, "kept": why})
            _audit(project, task_id, jid, by, "kept", why)
            continue
        wf_manager.forget_job(jid)                     # as after the user's Delete
        label_manager.remove_jobs([jid])
        _record(task_id, jid, {**rec, "removed": True})
        _audit(project, task_id, jid, by, "removed", job["workdir"])
        removed.append(jid)
    return {"removed": removed, "kept": kept, "refused": None}


def _record(task_id: str, job_id: str, rec: dict[str, Any]) -> None:
    """Write what happened to one attempt into the task, atomically (this runs in a thread)."""
    assistant_scripts.update(task_id, lambda task: task.setdefault("tidy", {}).__setitem__(job_id, rec))


def _audit(project: str, task_id: str, job_id: str, by: str, decision: str, detail: str) -> None:
    try:
        assistant_bridge.audit(project, {"action": "tidy_failed_attempt", "decision": decision, "task_id": task_id,
                                         "job_id": job_id, "by": by, "detail": detail})
    except Exception:  # noqa: BLE001 - the task record keeps it anyway
        log.exception("could not write the audit line of a tidy-up")


def tidy(task_id: str, by: str) -> dict[str, Any]:
    """``by``: "auto" (a later attempt of the task succeeded) or "user" (the card's button)."""
    if by not in ("auto", "user"):
        raise ValueError("by is 'auto' or 'user'")
    return _remove(str(task_id), by)

