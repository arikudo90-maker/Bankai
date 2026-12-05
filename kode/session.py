"""Append-only session transcripts (.kode/sessions/<id>.jsonl) with resume."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from .types import Message


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Session:
    def __init__(self, directory: Path, session_id: str | None = None, meta: dict | None = None):
        self.directory = Path(directory)
        self.id = session_id or (
            datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        )
        self.path = self.directory / f"{self.id}.jsonl"
        self.meta = meta or {}
        if session_id is None:
            self._write({"type": "meta", "t": _now(), **self.meta})

    # ---- writing ---------------------------------------------------------
    def _write(self, obj: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def log(self, message: Message) -> None:
        self._write({"type": "msg", "t": _now(), "msg": message.to_dict()})

    def event(self, kind: str, **data) -> None:
        self._write({"type": "event", "t": _now(), "kind": kind, **data})

    # ---- reading ---------------------------------------------------------
    @classmethod
    def load(cls, directory: Path, session_id: str) -> tuple["Session", list[Message], dict]:
        path = Path(directory) / f"{session_id}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Sesi tidak ditemukan: {session_id}")
        meta: dict = {}
        messages: list[Message] = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "meta":
                    meta = {k: v for k, v in obj.items() if k not in ("type", "t")}
                elif obj.get("type") == "msg" and isinstance(obj.get("msg"), dict):
                    messages.append(Message.from_dict(obj["msg"]))
        session = cls(Path(directory), session_id=session_id, meta=meta)
        return session, messages, meta

    @classmethod
    def list(cls, directory: Path) -> list[dict]:
        directory = Path(directory)
        if not directory.is_dir():
            return []
        rows = []
        for path in sorted(directory.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            meta: dict = {}
            count = 0
            try:
                with open(path, encoding="utf-8") as handle:
                    for line in handle:
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if obj.get("type") == "meta":
                            meta = obj
                        elif obj.get("type") == "msg":
                            count += 1
            except OSError:
                continue
            rows.append(
                {
                    "id": path.stem,
                    "mtime": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                    "messages": count,
                    "provider": meta.get("provider", "?"),
                    "model": meta.get("model", "?"),
                    "goal": (meta.get("goal") or "")[:70],
                }
            )
        return rows

    @staticmethod
    def latest_id(directory: Path) -> str | None:
        rows = Session.list(directory)
        return rows[0]["id"] if rows else None
