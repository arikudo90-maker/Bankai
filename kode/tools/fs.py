"""Filesystem tools: read, write, edit, list, glob, grep."""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
from pathlib import Path

from .base import (
    ExecContext,
    Tool,
    ToolError,
    ToolResult,
    optional_bool,
    optional_int,
    relative,
    require,
    resolve_path,
    truncate,
)

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea", ".mypy_cache", ".pytest_cache"}


class ReadFileTool(Tool):
    name = "read_file"
    read_only = True
    description = (
        "Read a text file inside the workspace and return its content with line numbers. "
        "Use offset (1-based start line) and limit for large files. Reads at most 2000 lines "
        "and 200k characters per call."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path to the file."},
            "offset": {"type": "integer", "description": "1-based line to start from."},
            "limit": {"type": "integer", "description": "Max lines to return (default 2000)."},
        },
        "required": ["path"],
    }

    def run(self, args, ctx) -> ToolResult:
        path = resolve_path(ctx, require(args, "path"))
        if not path.is_file():
            raise ToolError(f"File tidak ditemukan: {relative(ctx, path)}")
        raw = path.read_bytes()
        if b"\x00" in raw[:8192]:
            raise ToolError(f"File biner tidak bisa dibaca: {relative(ctx, path)}")
        text = raw.decode("utf-8", "replace")
        lines = text.splitlines()
        offset = max(1, optional_int(args, "offset", 1))
        limit = max(1, min(optional_int(args, "limit", 2000), 4000))
        selected = lines[offset - 1 : offset - 1 + limit]
        body = "\n".join(f"{offset + i:>6}\t{line}" for i, line in enumerate(selected))
        if not selected:
            body = "(kosong / melewati akhir file)"
        else:
            body += f"\n[{relative(ctx, path)}: baris {offset}-{offset + len(selected) - 1} dari {len(lines)}]"
        body = truncate(body, 200_000)
        return ToolResult(True, body, {"summary": f"{relative(ctx, path)} ({len(selected)} baris)", "path": str(path)})


class WriteFileTool(Tool):
    name = "write_file"
    description = (
        "Create a file or overwrite it with the complete given content. "
        "Parent directories are created automatically. Prefer edit_file for small changes "
        "to existing files so you do not lose other content."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path of the file."},
            "content": {"type": "string", "description": "Full file content to write."},
        },
        "required": ["path", "content"],
    }

    def run(self, args, ctx) -> ToolResult:
        path = resolve_path(ctx, require(args, "path"))
        content = args.get("content")
        if content is None:
            raise ToolError("Argumen 'content' wajib diisi.")
        content = str(content)
        old = ""
        if path.is_file():
            old = path.read_text(encoding="utf-8", errors="replace")
            if old == content:
                return ToolResult(True, f"Tidak ada perubahan: {relative(ctx, path)}", {"summary": f"unchanged {relative(ctx, path)}"})
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        diff = _unified(old, content, relative(ctx, path), limit=80)
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return ToolResult(
            True,
            f"Ditulis {len(content)} karakter ke {relative(ctx, path)}.\n{diff}".strip(),
            {"summary": f"wrote {relative(ctx, path)} ({lines} baris)", "path": str(path), "diff": diff},
        )


class EditFileTool(Tool):
    name = "edit_file"
    description = (
        "Replace an exact string in a file. old_string must occur exactly once unless "
        "replace_all is true. Include enough surrounding context to be unique. "
        "Whitespace and indentation must match exactly."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Relative path of the file."},
            "old_string": {"type": "string", "description": "Exact text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence."},
        },
        "required": ["path", "old_string", "new_string"],
    }

    def run(self, args, ctx) -> ToolResult:
        path = resolve_path(ctx, require(args, "path"))
        if not path.is_file():
            raise ToolError(f"File tidak ditemukan: {relative(ctx, path)}")
        old_string = require(args, "old_string")
        new_string = str(args.get("new_string") or "")
        if old_string == new_string:
            raise ToolError("old_string dan new_string identik; tidak ada yang diubah.")
        text = path.read_text(encoding="utf-8", errors="replace")
        count = text.count(old_string)
        if count == 0:
            raise ToolError(
                f"old_string tidak ditemukan di {relative(ctx, path)}. "
                "Baca file lagi dan salin teks persis (termasuk indentasi)."
            )
        replace_all = optional_bool(args, "replace_all")
        if count > 1 and not replace_all:
            raise ToolError(
                f"old_string ditemukan {count} kali. Tambahkan konteks agar unik, "
                "atau set replace_all=true."
            )
        updated = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(updated)
        diff = _unified(text, updated, relative(ctx, path), limit=80)
        added = sum(1 for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++"))
        removed = sum(1 for l in diff.splitlines() if l.startswith("-") and not l.startswith("---"))
        return ToolResult(
            True,
            diff or "Tidak ada perubahan terdeteksi.",
            {
                "summary": f"edited {relative(ctx, path)} (+{added} -{removed})",
                "path": str(path),
                "diff": diff,
            },
        )


class ListDirTool(Tool):
    name = "list_dir"
    read_only = True
    description = (
        "List files and directories under a path. Dirs are shown with a trailing slash. "
        "Set recursive=true for a shallow tree (max depth 3)."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory (default '.')."},
            "recursive": {"type": "boolean", "description": "Walk subdirectories."},
            "depth": {"type": "integer", "description": "Max depth when recursive (default 2)."},
        },
    }

    def run(self, args, ctx) -> ToolResult:
        base = resolve_path(ctx, str(args.get("path") or "."))
        if not base.is_dir():
            raise ToolError(f"Bukan direktori: {relative(ctx, base)}")
        recursive = optional_bool(args, "recursive")
        depth = max(1, min(optional_int(args, "depth", 2), 4))
        entries: list[str] = []
        limit = 400 if recursive else 800
        self._walk(base, entries, 0, depth, recursive, limit)
        if not entries:
            entries = ["(kosong)"]
        body = "\n".join(entries)
        return ToolResult(True, body, {"summary": f"{len(entries)} entri di {relative(ctx, base)}"})

    def _walk(self, directory: Path, out: list[str], level: int, depth: int, recursive: bool, limit: int) -> None:
        try:
            items = sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            out.append(f"! {directory.name}: {exc}")
            return
        for item in items:
            if len(out) >= limit:
                out.append("…(dibatasi)")
                return
            if item.name in SKIP_DIRS:
                continue
            indent = "  " * level
            if item.is_dir():
                out.append(f"{indent}{item.name}/")
                if recursive and level + 1 < depth:
                    self._walk(item, out, level + 1, depth, recursive, limit)
            else:
                try:
                    size = item.stat().st_size
                except OSError:
                    size = -1
                out.append(f"{indent}{item.name} ({_human_size(size)})")


class GlobTool(Tool):
    name = "glob"
    read_only = True
    description = (
        "Find files by glob pattern inside the workspace, e.g. '**/*.py' or 'src/**/*.ts'. "
        "Returns relative paths sorted alphabetically."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern, e.g. '**/*.py'."},
            "path": {"type": "string", "description": "Base directory (default '.')."},
            "limit": {"type": "integer", "description": "Max results (default 200)."},
        },
        "required": ["pattern"],
    }

    def run(self, args, ctx) -> ToolResult:
        pattern = require(args, "pattern")
        base = resolve_path(ctx, str(args.get("path") or "."))
        limit = max(1, min(optional_int(args, "limit", 200), 2000))
        root = base if base.is_dir() else base.parent
        matches = []
        try:
            iterator = root.glob(pattern) if ("/" in pattern or "\\" in pattern) else root.rglob(pattern)
            for item in iterator:
                if item.is_file() and not any(part in SKIP_DIRS for part in item.parts):
                    matches.append(item)
                    if len(matches) >= limit:
                        break
        except (OSError, ValueError) as exc:
            raise ToolError(f"Pattern tidak valid: {exc}") from exc
        paths = sorted(relative(ctx, p) for p in matches)
        if not paths:
            return ToolResult(True, f"Tidak ada file cocok untuk pattern '{pattern}' di {relative(ctx, root)}.", {"summary": "0 file"})
        return ToolResult(True, "\n".join(paths), {"summary": f"{len(paths)} file"})


class GrepTool(Tool):
    name = "grep"
    read_only = True
    description = (
        "Search file contents with a Python regular expression. Returns 'path:line: text'. "
        "Use glob to restrict filenames (e.g. '*.py') and path to restrict the directory. "
        "Skips hidden build dirs, binaries and very large files."
    )
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression."},
            "path": {"type": "string", "description": "File or directory (default '.')."},
            "glob": {"type": "string", "description": "Filename filter, e.g. '*.py'."},
            "case_insensitive": {"type": "boolean"},
            "max_results": {"type": "integer", "description": "Default 200."},
        },
        "required": ["pattern"],
    }

    def run(self, args, ctx) -> ToolResult:
        pattern = require(args, "pattern")
        flags = re.IGNORECASE if optional_bool(args, "case_insensitive") else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            raise ToolError(f"Regex tidak valid: {exc}") from exc
        base = resolve_path(ctx, str(args.get("path") or "."))
        name_filter = args.get("glob")
        limit = max(1, min(optional_int(args, "max_results", 200), 1000))
        results: list[str] = []
        truncated = False
        for file in self._iter_files(base, name_filter):
            try:
                if file.stat().st_size > 2_000_000:
                    continue
                raw = file.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                text = raw.decode("utf-8", "replace")
            except OSError:
                continue
            for line_no, line in enumerate(text.splitlines(), 1):
                if regex.search(line):
                    results.append(f"{relative(ctx, file)}:{line_no}: {line.strip()[:300]}")
                    if len(results) >= limit:
                        truncated = True
                        break
            if truncated:
                break
        if not results:
            return ToolResult(True, f"Tidak ada match untuk '{pattern}'.", {"summary": "0 match"})
        body = "\n".join(results)
        if truncated:
            body += f"\n…(dibatasi {limit} hasil)"
        return ToolResult(True, body, {"summary": f"{len(results)} match"})

    def _iter_files(self, base: Path, name_filter=None):
        if base.is_file():
            yield base
            return
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for name in files:
                if name_filter and not fnmatch.fnmatch(name, str(name_filter)):
                    continue
                yield Path(root) / name


def _human_size(size: int) -> str:
    if size < 0:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f}{unit}" if unit == "B" else f"{size:.1f}{unit}"
        size /= 1024
    return f"{size}B"


def _unified(old: str, new: str, label: str, limit: int = 60) -> str:
    diff = list(
        difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            lineterm="",
            n=3,
        )
    )
    if not diff:
        return ""
    if len(diff) > limit:
        diff = diff[:limit] + [f"…({len(diff) - limit} baris diff lagi)"]
    return "\n".join(diff)
