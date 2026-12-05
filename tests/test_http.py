"""Exercise the real HTTP + SSE path against a local fake provider server."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kode.agent import Agent
from kode.config import Config
from kode.providers.anthropic import AnthropicProvider
from kode.providers.openai import OpenAIProvider
from kode.session import Session
from kode.types import Message
from kode.ui import Console

TOOLS = [
    {
        "name": "read_file",
        "description": "read",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    }
]


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # silence test output
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.last = {"path": self.path, "headers": self.headers, "body": body}

        if "/e2e/" in self.path:
            self._e2e_stream()
            return

        if self.path.endswith("/messages"):
            if body.get("stream"):
                self._anthropic_stream()
            else:
                self._json(
                    {
                        "content": [{"type": "text", "text": "SUMMARY"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 3, "output_tokens": 1},
                    }
                )
            return

        if body.get("stream"):
            chunks = [
                {"choices": [{"delta": {"content": "Hel"}}]},
                {"choices": [{"delta": {"content": "lo"}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self._json(
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "SUMMARY"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                }
            )

    def _e2e_stream(self):
        self.server.e2e_count = getattr(self.server, "e2e_count", 0) + 1
        if self.server.e2e_count == 1:
            call = {
                "index": 0,
                "id": "call_write",
                "function": {"name": "write_file", "arguments": json.dumps({"path": "out.txt", "content": "hi"})},
            }
        else:
            call = {
                "index": 0,
                "id": "call_finish",
                "function": {"name": "finish", "arguments": json.dumps({"summary": "done"})},
            }
        chunks = [
            {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 6, "completion_tokens": 1}},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")

    def _anthropic_stream(self):
        events = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 7}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "t1", "name": "read_file"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"path": "a.txt"}'},
            },
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 3}},
            {"type": "message_stop"},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in events:
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode("utf-8"))

    def _json(self, payload):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class HttpProviderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _cfg(self, kind: str) -> Config:
        return Config(
            provider="anthropic" if kind == "anthropic" else "openai",
            kind=kind,
            model="test-model",
            base_url=f"http://127.0.0.1:{self.port}/v1",
            api_key="secret-key",
        )

    def test_openai_stream_over_http(self):
        provider = OpenAIProvider(self._cfg("openai"))
        chunks: list[str] = []
        turn = provider.complete("sys", [Message("user", "hi")], TOOLS, on_text=chunks.append)
        self.assertEqual("".join(chunks), "Hello")
        self.assertEqual(turn.text, "Hello")
        self.assertEqual(turn.tool_calls[0].args, {"path": "a.txt"})
        self.assertEqual(turn.usage.input_tokens, 5)

        last = self.server.last
        self.assertEqual(last["path"], "/v1/chat/completions")
        self.assertEqual(last["headers"].get("Authorization"), "Bearer secret-key")
        self.assertTrue(last["body"]["stream"])
        self.assertEqual(last["body"]["tools"][0]["type"], "function")

    def test_openai_non_stream_over_http(self):
        provider = OpenAIProvider(self._cfg("openai"))
        turn = provider.complete("sys", [Message("user", "hi")], [], stream=False, max_tokens=100)
        self.assertEqual(turn.text, "SUMMARY")
        self.assertEqual(turn.usage.input_tokens, 4)

    def test_anthropic_stream_over_http(self):
        provider = AnthropicProvider(self._cfg("anthropic"))
        chunks: list[str] = []
        turn = provider.complete("sys", [Message("user", "hi")], TOOLS, on_text=chunks.append)
        self.assertEqual("".join(chunks), "Hi")
        self.assertEqual(turn.tool_calls[0].name, "read_file")
        self.assertEqual(turn.tool_calls[0].args, {"path": "a.txt"})
        self.assertEqual(turn.usage.input_tokens, 7)
        self.assertEqual(turn.usage.output_tokens, 3)

        last = self.server.last
        self.assertEqual(last["path"], "/v1/messages")
        self.assertEqual(last["headers"].get("x-api-key"), "secret-key")
        self.assertEqual(last["body"]["tools"][0]["input_schema"]["type"], "object")
        self.assertIn("system", last["body"])

    def test_anthropic_non_stream_over_http(self):
        provider = AnthropicProvider(self._cfg("anthropic"))
        turn = provider.complete("sys", [Message("user", "hi")], [], stream=False)
        self.assertEqual(turn.text, "SUMMARY")

    def test_agent_end_to_end_over_http(self):
        self.server.e2e_count = 0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = Config(
                provider="openai",
                kind="openai",
                model="test-model",
                base_url=f"http://127.0.0.1:{self.port}/e2e/v1",
                api_key="secret-key",
                workspace=str(root),
                session_dir=str(root / ".kode" / "sessions"),
                approval="auto",
            )
            session = Session(Path(cfg.session_dir), meta={"goal": "e2e"})
            agent = Agent(
                cfg,
                OpenAIProvider(cfg),
                Console(quiet=True, color=False, interactive=False),
                session,
                approve=None,
            )
            result = agent.run("write out.txt")
            self.assertEqual(result["reason"], "finished")
            self.assertEqual(result["turns"], 2)
            self.assertEqual((root / "out.txt").read_text(), "hi")
            roles = [m["role"] for m in self.server.last["body"]["messages"]]
            self.assertIn("assistant", roles)
            self.assertIn("tool", roles)


if __name__ == "__main__":
    unittest.main()
