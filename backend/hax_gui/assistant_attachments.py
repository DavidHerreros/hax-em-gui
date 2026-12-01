"""Files the user attaches to a chat message: stored where the server chooses, under names it sanitises.

A chat in a project keeps them in ``<project>/assistant_attachments/<chat id>/`` (project data, so a script may be
given them); a chat without a project in ``<data dir>/assistant_attachments/<chat id>/`` (the model reads them,
scripts cannot). Uploading is the user's action; nothing here overwrites, moves or removes a file, and the model has
no way to call it. A message refers to its files by their stored names only, never by a path."""

from __future__ import annotations

import os
import re
import shutil
import stat
import unicodedata
from pathlib import Path
from typing import Any, Optional

from . import projects
from .config import settings

FOLDER = "assistant_attachments"
CACHE = ".text"                       # inside a chat's folder: the assistant's extracted PDF text (no upload has a
                                      # leading dot, so no file can take this name)
MAX_FILE_BYTES = 20 * 2**20
MAX_PER_MESSAGE = 8
MAX_PER_CHAT = 64
MAX_CHAT_BYTES = 256 * 2**20
MIN_FREE_BYTES = 512 * 2**20          # the disk keeps at least this much after an upload
MAX_NAME = 120                        # bytes of a stored name (UTF-8)
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
               ".webp": "image/webp", ".bmp": "image/bmp"}
NO_PROJECT_NOTE = "This chat has no project: the assistant can read the file, but scripts cannot use it."
PRIVACY_NOTE = "Attached files are sent to the model provider (excerpts, and images when the model sees images)."
_CHAT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class AttachmentError(ValueError):
    def __init__(self, message: str, status: int = 422) -> None:
        super().__init__(message)
        self.status = status


def sanitize(name: Any) -> str:
    """A plain file name from what the client calls the file: its last component, printable, no leading dot."""
    text = unicodedata.normalize("NFC", str(name or ""))
    text = re.split(r"[\\/]", text)[-1]
    text = "".join(c for c in text if unicodedata.category(c)[0] != "C")
    text = re.sub(r"\s+", " ", re.sub(r"[^\w.()+ -]", "_", text)).strip(" .")
    if not text or set(text) <= {".", "_"}:
        text = "file"
    stem, dot, suffix = text.rpartition(".")
    stem, suffix = (stem, "." + suffix) if dot and stem and len(suffix) <= 10 else (text, "")
    while len((stem + suffix).encode()) > MAX_NAME:
        stem = stem[:-1]
    return (stem.rstrip(" .") or "file") + suffix


def _home(chat: dict) -> Path:
    """Where the chat's new files go: its project's folder, or the data dir's for a chat without a project."""
    cid = str(chat.get("id") or "")
    if not _CHAT_ID.match(cid):
        raise AttachmentError("bad chat id")
    if not chat.get("project_id"):
        return Path(settings.data_dir) / FOLDER / cid
    folder = projects.dir_for(chat["project_id"])
    if folder is None:
        raise AttachmentError("the chat's project folder is not available", 409)
    return Path(folder) / FOLDER / cid


def _folders(chat: dict) -> list[Path]:
    """Where the chat's files are looked for: its folder, then the data dir's (a chat moved into a project keeps
    the files it had before)."""
    out = []
    try:
        out.append(_home(chat))
    except AttachmentError:
        pass
    cid = str(chat.get("id") or "")
    spare = Path(settings.data_dir) / FOLDER / cid
    return out + ([spare] if _CHAT_ID.match(cid) and spare not in out else [])


def _dir_fd(path: Path, create: bool) -> int:
    """An open descriptor of ``path``, a real folder (no link at any of its last two levels); created if asked."""
    for p in (path.parent, path):
        if create:
            try:
                os.mkdir(p, 0o700)
            except FileExistsError:
                pass
        st = os.lstat(p)
        if not stat.S_ISDIR(st.st_mode):
            raise AttachmentError(f"{p} is not a folder (a link or a file is in its place)", 409)
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)


def _entries(dfd: int) -> list[os.stat_result]:
    out = []
    for name in os.listdir(dfd):
        try:
            out.append(os.stat(name, dir_fd=dfd, follow_symlinks=False))
        except OSError:
            continue
    return out


def store(chat: dict, name: Any, data: bytes) -> dict:
    """Write an uploaded file into the chat's folder under a new unique name (never over anything, never through a
    link); refused over the per-chat caps or when the disk would run low."""
    if len(data) > MAX_FILE_BYTES:
        raise AttachmentError(f"the file is larger than {MAX_FILE_BYTES // 2**20} MB", 413)
    folder = _home(chat)
    dfd = _dir_fd(folder, create=True)
    try:
        present = [st for st in _entries(dfd) if stat.S_ISREG(st.st_mode)]
        if len(present) >= MAX_PER_CHAT:
            raise AttachmentError(f"this chat already has {MAX_PER_CHAT} attached files; start a new chat", 409)
        if sum(st.st_size for st in present) + len(data) > MAX_CHAT_BYTES:
            raise AttachmentError(f"this chat's attached files would pass {MAX_CHAT_BYTES // 2**20} MB", 413)
        if shutil.disk_usage(folder).free - len(data) < MIN_FREE_BYTES:
            raise AttachmentError("the disk is nearly full", 507)
        base = sanitize(name)
        stem, dot, suffix = base.rpartition(".")
        stem, suffix = (stem, dot + suffix) if dot and stem else (base, "")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        for k in range(1, MAX_PER_CHAT * 4):
            tail, cut = (f"-{k}{suffix}", stem) if k > 1 else ("", base)
            while len((cut + tail).encode()) > MAX_NAME:    # a numbered name stays within the name limit
                cut = cut[:-1]
            stored = cut + tail
            try:
                fd = os.open(stored, flags, 0o600, dir_fd=dfd)
            except FileExistsError:
                continue                   # a file, folder or link of that name: the next name
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            return describe(chat, stored, len(data))
        raise AttachmentError("no free name for this file", 409)
    finally:
        os.close(dfd)


def describe(chat: dict, stored: str, size: int) -> dict:
    kind = "file"
    try:
        from hax_assistant.attachments import kind_of
        kind = kind_of(stored)
    except ImportError:
        pass
    return {"id": stored, "name": stored, "size": size, "kind": kind, "scripts": bool(chat.get("project_id")),
            **({} if chat.get("project_id") else {"note": NO_PROJECT_NOTE})}


def _find(chat: dict, stored: str) -> Optional[tuple[Path, os.stat_result]]:
    if not isinstance(stored, str) or stored != sanitize(stored):
        return None
    for folder in _folders(chat):
        try:
            dfd = _dir_fd(folder, create=False)
        except (OSError, AttachmentError):
            continue
        try:
            st = os.stat(stored, dir_fd=dfd, follow_symlinks=False)
        except OSError:
            continue
        finally:
            os.close(dfd)
        if stat.S_ISREG(st.st_mode):
            return folder / stored, st
    return None


def resolve(chat: Optional[dict], messages: list) -> list[dict]:
    """The chat's attached files for a turn, from the stored names the messages carry (the last user message's are
    ``current``): ``[{"handle", "name", "path", "size", "current"}]``. Unknown names are left out; at most
    MAX_PER_MESSAGE are read per message and MAX_PER_CHAT in all."""
    if not chat:
        return []
    users = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    out: dict[str, dict] = {}
    for k, m in enumerate(users):
        names = m.get("attachments") if isinstance(m.get("attachments"), list) else []
        last = k == len(users) - 1
        for ref in names[:MAX_PER_MESSAGE]:
            stored = ref.get("id") if isinstance(ref, dict) else ref
            hit = _find(chat, stored)
            if hit is None:
                continue
            path, st = hit
            out.pop(stored, None)                  # attached again: it moves to the newest message
            out[stored] = {"handle": stored, "name": stored, "path": str(path), "size": st.st_size, "current": last,
                           "cache": str(path.parent / CACHE)}
    return list(out.values())[-MAX_PER_CHAT:]


def read_image(chat: dict, stored: str) -> tuple[bytes, str]:
    """An attached image's bytes (for its thumbnail), read without following a link."""
    media = IMAGE_TYPES.get(Path(str(stored)).suffix.lower())
    hit = _find(chat, stored) if media else None
    if hit is None:
        raise AttachmentError("no such attached image", 404)
    fd = os.open(hit[0], os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise AttachmentError("no such attached image", 404)
        return f.read(MAX_FILE_BYTES + 1), media
