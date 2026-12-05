"""Offline test suite: tools, converters, streaming parsers, loop, compaction, sessions."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kode.agent import Agent
from kode.cli import ApprovalPolicy, _command
from kode.compactor import compact, estimate_tokens, summarize
from kode.config import Config
from kode.providers.anthropic import AnthropicProvider
from kode.providers.base import ProviderError
from kode.providers.fake import FakeProvider
from kode.providers.openai import OpenAIProvider
from kode.session import Session
from kode.tools.base import ExecContext, ToolError
from kode.tools.fs import EditFileTool, GrepTool, ReadFileTool, WriteFileTool
from kode.tools.shell import RunCommandTool
from kode.types import Message, ToolCall, Turn, Usage
from kode.ui import Console


class FakeResp:
    def __init__(self, lines: list[str]):
        self.lines = [line.encode("utf-8") for line in lines]

    def readline(self) -> bytes:
        return self.lines.pop(0) if self.lines else b""

    def close(self) -> None:
        pass


def sse(obj_or_raw) -> str:
    payload = obj_or_raw if isinstance(obj_or_raw, str) else json.dumps(obj_or_raw)
    return f"data: {payload}\n\n"


def make_cfg(root: Path, **overrides) -> Config:
    cfg = Config(
        provider="fake",
        kind="fake",
        model="fake-model",
        base_url="fake://local",
        api_key="test",
        workspace=str(root),
        session_dir=str(root / ".kode" / "sessions"),
        context_window=32_768,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def make_agent(provider, root: Path, cfg: Config | None = None) -> Agent:
    cfg = cfg or make_cfg(root)
    session = Session(Path(cfg.session_dir), meta={"goal": "test"})
    console = Console(quiet=True, color=False, interactive=False)
    return Agent(cfg, provider, console, session, approve=None)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ctx = ExecContext(root=self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_read_edit_roundtrip(self):
        writer, reader, editor = WriteFileTool(), ReadFileTool(), EditFileTool()
        result = writer.run({"path": "pkg/a.py", "content": "x = 1\ny = 2\n"}, self.ctx)
        self.assertTrue(result.ok)
        self.assertEqual((self.root / "pkg" / "a.py").read_text(), "x = 1\ny = 2\n")

        text = reader.run({"path": "pkg/a.py"}, self.ctx).content
        self.assertIn("x = 1", text)
        self.assertIn("baris 1-2", text)

        result = editor.run(
            {"path": "pkg/a.py", "old_string": "x = 1", "new_string": "x = 10"}, self.ctx
        )
        self.assertTrue(result.ok)
        self.assertEqual((self.root / "pkg" / "a.py").read_text(), "x = 10\ny = 2\n")
        self.assertIn("+x = 10", result.meta["diff"])

    def test_edit_requires_unique_match(self):
        (self.root / "f.txt").write_text("a a a", encoding="utf-8")
        with self.assertRaises(ToolError):
            EditFileTool().run({"path": "f.txt", "old_string": "a", "new_string": "b"}, self.ctx)
        result = EditFileTool().run(
            {"path": "f.txt", "old_string": "a", "new_string": "b", "replace_all": True}, self.ctx
        )
        self.assertEqual((self.root / "f.txt").read_text(), "b b b")
        self.assertEqual(result.meta["summary"], "edited f.txt (+1 -1)")

    def test_edit_missing_string_reports_error(self):
        (self.root / "f.txt").write_text("hello", encoding="utf-8")
        with self.assertRaises(ToolError):
            EditFileTool().run({"path": "f.txt", "old_string": "zzz", "new_string": "b"}, self.ctx)

    def test_path_escape_is_blocked(self):
        with self.assertRaises(ToolError):
            ReadFileTool().run({"path": "../outside.txt"}, self.ctx)

    def test_grep(self):
        (self.root / "a.py").write_text("def foo():\n    pass\n", encoding="utf-8")
        (self.root / "b.txt").write_text("def foo\n", encoding="utf-8")
        result = GrepTool().run({"pattern": "def foo", "glob": "*.py"}, self.ctx)
        self.assertIn("a.py:1", result.content)
        self.assertNotIn("b.txt", result.content)

    def test_run_command(self):
        result = RunCommandTool().run({"command": 'python -c "print(6*7)"'}, self.ctx)
        self.assertTrue(result.ok)
        self.assertIn("42", result.content)
        self.assertEqual(result.meta["exit_code"], 0)

    def test_run_command_failure(self):
        result = RunCommandTool().run({"command": 'python -c "import sys; sys.exit(3)"'}, self.ctx)
        self.assertFalse(result.ok)
        self.assertEqual(result.meta["exit_code"], 3)


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(
            provider="openai",
            kind="openai",
            model="gpt-4.1",
            base_url="https://example.com/v1",
            api_key="key",
        )
        self.messages = [
            Message("user", "hi"),
            Message(
                "assistant",
                "",
                tool_calls=[
                    ToolCall("c1", "read_file", {"path": "a.txt"}),
                    ToolCall("c2", "read_file", {"path": "b.txt"}),
                ],
            ),
            Message("tool", "A", tool_call_id="c1", name="read_file"),
            Message("tool", "B", tool_call_id="c2", name="read_file"),
            Message("assistant", "done"),
        ]

    def test_openai_conversion(self):
        converted = OpenAIProvider(self.cfg)._convert("sys", self.messages)
        self.assertEqual(converted[0], {"role": "system", "content": "sys"})
        self.assertEqual([m["role"] for m in converted], ["system", "user", "assistant", "tool", "tool", "assistant"])
        assistant = converted[2]
        self.assertEqual(json.loads(assistant["tool_calls"][0]["function"]["arguments"]), {"path": "a.txt"})
        self.assertEqual(converted[3], {"role": "tool", "tool_call_id": "c1", "content": "A"})

    def test_anthropic_merges_consecutive_tool_results(self):
        converted = AnthropicProvider(self.cfg)._convert(self.messages)
        roles = [m["role"] for m in converted]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant"])
        tool_results = converted[2]["content"]
        self.assertEqual([b["type"] for b in tool_results], ["tool_result", "tool_result"])
        tool_use = converted[1]["content"][0]
        self.assertEqual(tool_use["type"], "tool_use")
        self.assertEqual(tool_use["input"], {"path": "a.txt"})

    def test_openai_stream_parsing(self):
        provider = OpenAIProvider(self.cfg)
        lines = [
            sse({"choices": [{"delta": {"content": "Hel"}}]}),
            sse({"choices": [{"delta": {"content": "lo"}}]}),
            sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "function": {"name": "read_file", "arguments": '{"path":'},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ),
            sse(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": ' "a.txt"}'}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            ),
            sse({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4}}),
            sse("[DONE]"),
        ]
        chunks: list[str] = []
        turn = provider._parse_stream(FakeResp(lines), chunks.append)
        self.assertEqual("".join(chunks), "Hello")
        self.assertEqual(turn.text, "Hello")
        self.assertEqual(len(turn.tool_calls), 1)
        self.assertEqual(turn.tool_calls[0].args, {"path": "a.txt"})
        self.assertEqual(turn.usage.input_tokens, 11)
        self.assertEqual(turn.stop_reason, "tool_calls")

    def test_anthropic_stream_parsing(self):
        provider = AnthropicProvider(self.cfg)
        events = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 20}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi "}},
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
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
        ]
        lines = []
        for event in events:
            lines.append(f"event: {event['type']}\n")
            lines.append(sse(event))
        turn = provider._parse_stream(FakeResp(lines), None)
        self.assertEqual(turn.text, "Hi ")
        self.assertEqual(turn.tool_calls[0].name, "read_file")
        self.assertEqual(turn.tool_calls[0].args, {"path": "a.txt"})
        self.assertEqual(turn.usage.input_tokens, 20)
        self.assertEqual(turn.usage.output_tokens, 9)
        self.assertEqual(turn.stop_reason, "tool_use")


class AgentLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_loop_executes_tools_and_finishes(self):
        script = [
            Turn(tool_calls=[ToolCall("1", "write_file", {"path": "a.txt", "content": "hi"})]),
            Turn(tool_calls=[ToolCall("2", "finish", {"summary": "wrote a.txt"})]),
        ]
        agent = make_agent(FakeProvider(script=script), self.root)
        result = agent.run("write a file")
        self.assertEqual(result["reason"], "finished")
        self.assertEqual(result["summary"], "wrote a.txt")
        self.assertEqual((self.root / "a.txt").read_text(), "hi")
        self.assertTrue(any(m.role == "tool" and "Ditulis" in m.content for m in agent.messages))
        self.assertTrue(agent.session.path.is_file())

    def test_loop_detector_stops_repeating_calls(self):
        (self.root / "a.txt").write_text("static", encoding="utf-8")

        def responder(system, messages, tools, stream):
            return Turn(tool_calls=[ToolCall("same", "read_file", {"path": "a.txt"})])

        agent = make_agent(FakeProvider(responder=responder), self.root)
        result = agent.run("read forever")
        self.assertEqual(result["reason"], "loop_detected")
        self.assertEqual(result["turns"], 5)

    def test_empty_response_nudges_then_gives_up(self):
        def responder(system, messages, tools, stream):
            return Turn(text="")

        agent = make_agent(FakeProvider(responder=responder), self.root)
        result = agent.run("do something")
        self.assertEqual(result["reason"], "empty_response")
        self.assertEqual(result["turns"], 3)

    def test_compact_preserves_goal_and_shrinks_context(self):
        big = "x" * 3000
        messages = [
            Message("user", "GOAL: build the thing"),
            Message("assistant", big),
            Message("user", big),
            Message("assistant", big),
            Message("user", big),
            Message("assistant", big),
            Message("user", "recent user turn"),
            Message("assistant", "recent assistant turn"),
        ]

        def responder(system, messages, tools, stream):
            return Turn(text="HANDOFF " * 40)

        provider = FakeProvider(responder=responder)
        cfg = make_cfg(self.root, context_window=2000, keep_tail=2)
        new_messages, note = compact(provider, cfg, "sys", messages, "GOAL: build the thing")
        self.assertIn("HANDOFF", note)
        self.assertEqual(new_messages[0].content, "GOAL: build the thing")
        self.assertIn("[CONTEXT COMPACTION", new_messages[1].content)
        self.assertEqual(new_messages[-1].content, "recent assistant turn")
        self.assertLess(
            estimate_tokens("sys", new_messages),
            estimate_tokens("sys", messages),
        )

    def test_summarize_falls_back_when_provider_fails(self):
        def responder(system, messages, tools, stream):
            raise ProviderError("no summarizer")

        messages = [Message("user", "goal"), Message("assistant", "did stuff")]
        text = summarize(FakeProvider(responder=responder), make_cfg(self.root), messages, "goal", None)
        self.assertIn("GOAL: goal", text)
        self.assertIn("RECENT NOTES", text)

    def test_interactive_compaction_triggered_by_agent(self):
        big = "y" * 5000
        messages = []
        for i in range(10):
            messages.append(Message("user" if i % 2 == 0 else "assistant", f"{i}:" + big))

        def responder(system, messages, tools, stream):
            if not tools:  # summarizer call
                return Turn(text="SUM " * 60)
            return Turn(tool_calls=[ToolCall("f", "finish", {"summary": "ok"})])

        cfg = make_cfg(self.root, context_window=2000, keep_tail=2, compact_at=0.5)
        agent = make_agent(FakeProvider(responder=responder), self.root, cfg)
        agent.messages = list(messages)
        agent.goal = "goal"
        self.assertTrue(agent._compact(force=True))
        self.assertLess(len(agent.messages), len(messages))
        self.assertTrue(any("[CONTEXT COMPACTION" in m.content for m in agent.messages))


class SessionTests(unittest.TestCase):
    def test_save_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "sessions"
            session = Session(directory, meta={"goal": "x", "provider": "p", "model": "m"})
            session.log(Message("user", "hello"))
            session.log(Message("assistant", "world"))
            session.event("run", goal="hello")

            loaded, messages, meta = Session.load(directory, session.id)
            self.assertEqual(loaded.id, session.id)
            self.assertEqual([m.content for m in messages], ["hello", "world"])
            self.assertEqual(meta["model"], "m")
            self.assertEqual(Session.latest_id(directory), session.id)


class RepoCommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.console = Console(quiet=True, color=False, interactive=False)
        self.agent = make_agent(FakeProvider(script=[]), self.root, self.cfg)
        self.approver = ApprovalPolicy("ask", self.console)

    def tearDown(self):
        self.tmp.cleanup()

    def test_model_and_approval_switch(self):
        _command("/model gpt-x", self.agent, self.console, self.cfg, self.approver)
        self.assertEqual(self.cfg.model, "gpt-x")
        self.assertEqual(self.agent.provider.cfg.model, "gpt-x")
        _command("/approval auto", self.agent, self.console, self.cfg, self.approver)
        self.assertEqual(self.cfg.approval, "auto")
        self.assertEqual(self.approver.mode, "auto")

    def test_clear_resets_conversation_and_todos(self):
        self.agent.messages = [Message("user", "hi")]
        self.agent.goal = "hi"
        self.agent.exec_ctx.state["todos"] = [{"content": "x", "status": "pending"}]
        _command("/clear", self.agent, self.console, self.cfg, self.approver)
        self.assertEqual(self.agent.messages, [])
        self.assertEqual(self.agent.goal, "")
        self.assertNotIn("todos", self.agent.exec_ctx.state)

    def test_resume_command_loads_history(self):
        self.agent.session.log(Message("user", "earlier task"))
        self.agent.session.log(Message("assistant", "done"))
        _command(f"/resume {self.agent.session.id}", self.agent, self.console, self.cfg, self.approver)
        self.assertEqual([m.content for m in self.agent.messages], ["earlier task", "done"])

    def test_unknown_command_is_harmless(self):
        self.assertIsNone(
            _command("/nope", self.agent, self.console, self.cfg, self.approver)
        )


class ApprovalPolicyTests(unittest.TestCase):
    def test_auto_allows_safe_and_denies_dangerous_without_tty(self):
        policy = ApprovalPolicy("auto", Console(quiet=True, color=False, interactive=False))
        shell = RunCommandTool()
        self.assertTrue(policy(shell, {"command": "python --version"}))
        self.assertFalse(policy(shell, {"command": "rm -rf /"}))

    def test_yolo_allows_dangerous(self):
        policy = ApprovalPolicy("yolo", Console(quiet=True, color=False, interactive=False))
        self.assertTrue(policy(RunCommandTool(), {"command": "rm -rf /"}))


if __name__ == "__main__":
    unittest.main()
