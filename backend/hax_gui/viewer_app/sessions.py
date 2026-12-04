"""Saved landscape-viewer sessions: one folder per run, three files per session.

``<id>.json``        the small record a list shows (name, dates, summary)
``<id>.state.json``  what the browser needs to rebuild itself (layers, view, colours)
``<id>.npz``         what the backend needs first (the filter's rows, generated latents)

Split so that listing never parses a state file, which holds every layer's indices.
Standalone (no sibling imports): the viewer backend imports it script-style and the main
GUI imports it as ``hax_gui.viewer_app.sessions``.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any

_ID = re.compile(r"^[0-9a-f]{12}$")
MAX_NAME = 80


class SessionError(ValueError):
    """A request the user can fix (bad or duplicate name, unknown session)."""


def _write(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


class SessionStore:
    def __init__(self, folder: str | os.PathLike) -> None:
        self.folder = Path(folder).expanduser()

    def _meta(self, sid: str) -> Path:
        if not _ID.match(str(sid)):
            raise SessionError("unknown session")
        return self.folder / f"{sid}.json"

    def list(self) -> list[dict[str, Any]]:
        out = []
        if self.folder.is_dir():
            for p in self.folder.glob("*.json"):
                if not _ID.match(p.stem):
                    continue          # the .state.json files, and anything foreign
                try:
                    out.append(json.loads(p.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    continue
        return sorted(out, key=lambda m: m.get("updated", 0), reverse=True)

    def get(self, sid: str) -> dict[str, Any]:
        try:
            return json.loads(self._meta(sid).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SessionError("unknown session")

    def _name(self, name: str | None, skip: str | None = None) -> str:
        name = " ".join(str(name or "").split())
        if not name:
            raise SessionError("give the session a name")
        if len(name) > MAX_NAME:
            raise SessionError(f"session names are at most {MAX_NAME} characters")
        if any(m.get("name", "").casefold() == name.casefold() and m.get("id") != skip
               for m in self.list()):
            raise SessionError("this run already has a session with that name")
        return name

    def save(self, sid: str | None, name: str | None, state: dict, summary: dict | None = None,
             arrays: dict | None = None) -> dict[str, Any]:
        """Write a session. ``sid`` None creates one (``name`` required); otherwise the
        session is overwritten and keeps its name unless a new one is given."""
        now = time.time()
        if sid is None:
            meta = {"id": secrets.token_hex(6), "name": self._name(name), "created": now}
        else:
            meta = self.get(sid)
            if name is not None:
                meta["name"] = self._name(name, skip=sid)
        meta["updated"] = now
        meta["summary"] = summary or {}
        self.folder.mkdir(parents=True, exist_ok=True)
        base = self.folder / meta["id"]
        npz = base.with_suffix(".npz")
        if arrays:
            import numpy as np
            tmp = self.folder / f"{meta['id']}.tmp.npz"
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, npz)
        else:
            npz.unlink(missing_ok=True)
        _write(self.folder / f"{meta['id']}.state.json", state)
        _write(base.with_suffix(".json"), meta)     # last: a listed session is a complete one
        return meta

    def state(self, sid: str) -> dict:
        self.get(sid)
        try:
            return json.loads((self.folder / f"{sid}.state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise SessionError("this session's saved state cannot be read")

    def arrays(self, sid: str) -> dict:
        self.get(sid)
        path = self.folder / f"{sid}.npz"
        if not path.is_file():
            return {}
        import numpy as np
        with np.load(path) as z:
            return {k: z[k] for k in z.files}

    def rename(self, sid: str, name: str) -> dict[str, Any]:
        meta = self.get(sid)
        meta["name"] = self._name(name, skip=sid)
        _write(self._meta(sid), meta)
        return meta

    def delete(self, sid: str) -> None:
        meta = self._meta(sid)
        if not meta.is_file():
            raise SessionError("unknown session")
        meta.unlink()
        for suffix in (".state.json", ".npz"):
            (self.folder / f"{sid}{suffix}").unlink(missing_ok=True)
