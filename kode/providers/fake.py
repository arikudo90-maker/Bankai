"""Scripted provider for tests and the offline `--demo` mode."""

from __future__ import annotations

import time
from typing import Callable

from ..config import Config
from ..types import Message, ToolCall, Turn, Usage
from .base import Provider


class FakeProvider(Provider):
    name = "fake"

    def __init__(
        self,
        cfg: Config | None = None,
        script: list[Turn] | None = None,
        responder: Callable[..., Turn] | None = None,
    ):
        super().__init__(cfg or Config(base_url="fake://local", model="fake"))
        self.script = list(script or [])
        self.responder = responder
        self.calls: list[dict] = []

    def _payload(self, system, messages, tools, max_tokens, stream):  # pragma: no cover
        return {}

    def _headers(self):  # pragma: no cover
        return {}

    def _parse_stream(self, resp, on_text):  # pragma: no cover
        raise NotImplementedError

    def _parse_full(self, resp):  # pragma: no cover
        raise NotImplementedError

    def complete(self, system, messages, tools, on_text=None, max_tokens=None, stream=True) -> Turn:
        self.calls.append(
            {"system": system, "messages": list(messages), "tools": list(tools), "stream": stream}
        )
        if self.responder is not None:
            turn = self.responder(system, messages, tools, stream)
        elif self.script:
            turn = self.script.pop(0)
        else:
            turn = Turn(text="(fake provider: script exhausted)")

        if on_text and turn.text:
            step = max(12, len(turn.text) // 8)
            for i in range(0, len(turn.text), step):
                on_text(turn.text[i : i + step])
                time.sleep(0.004)
        return turn


def _call(idx: int, name: str, args: dict) -> ToolCall:
    return ToolCall(id=f"demo_{idx}", name=name, args=args)


HELLO_PY = '''def greet(name: str) -> str:
    return f"Halo, {name}!"


def add(a: int, b: int) -> int:
    return a + b


if __name__ == "__main__":
    print(greet("dunia"))
    print("2 + 3 =", add(2, 3))
'''


def build_demo_provider() -> FakeProvider:
    script = [
        Turn(
            text="Saya akan menyelesaikannya dalam beberapa langkah: rencana, tulis kode, jalankan, lalu verifikasi.",
            tool_calls=[
                _call(
                    1,
                    "todo_write",
                    {
                        "todos": [
                            {"content": "Buat file hello.py", "status": "in_progress"},
                            {"content": "Jalankan dan verifikasi output", "status": "pending"},
                            {"content": "Tandai tugas selesai", "status": "pending"},
                        ]
                    },
                )
            ],
            usage=Usage(120, 60),
        ),
        Turn(
            text="Menulis program contoh.",
            tool_calls=[_call(2, "write_file", {"path": "hello.py", "content": HELLO_PY})],
            usage=Usage(200, 120),
        ),
        Turn(
            text="Menjalankan program untuk memastikan hasilnya benar.",
            tool_calls=[_call(3, "run_command", {"command": "python hello.py"})],
            usage=Usage(260, 80),
        ),
        Turn(
            text="Verifikasi berhasil.",
            tool_calls=[
                _call(
                    4,
                    "todo_write",
                    {
                        "todos": [
                            {"content": "Buat file hello.py", "status": "completed"},
                            {"content": "Jalankan dan verifikasi output", "status": "completed"},
                            {"content": "Tandai tugas selesai", "status": "completed"},
                        ]
                    },
                )
            ],
            usage=Usage(300, 40),
        ),
        Turn(
            text="",
            tool_calls=[
                _call(
                    5,
                    "finish",
                    {
                        "summary": "Demo selesai: hello.py dibuat, dijalankan, dan output terverifikasi (Halo, dunia! / 2 + 3 = 5)."
                    },
                )
            ],
            usage=Usage(320, 30),
        ),
    ]
    return FakeProvider(script=script)
