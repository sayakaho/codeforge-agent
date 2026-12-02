"""Syntax-verified incremental patch engine supporting SEARCH/REPLACE and Unified Diff."""

from __future__ import annotations

import ast
import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from codeforge.exceptions import PatchApplicationError


@dataclass
class SearchReplaceBlock:
    search: str
    replace: str


@dataclass
class PatchResult:
    file_path: str
    hunks_applied: int
    lines_added: int
    lines_deleted: int
    unified_diff: str


_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchEngine:
    """Applies atomic incremental file edits with pre-write syntax validation."""

    def apply_search_replace(
        self,
        target_path: Path,
        blocks: list[SearchReplaceBlock],
        *,
        display_path: str | None = None,
    ) -> PatchResult:
        if not target_path.exists():
            raise PatchApplicationError(f"Target file does not exist: {display_path or target_path}")
        if not blocks:
            raise PatchApplicationError("No SEARCH/REPLACE blocks provided.")

        original = target_path.read_text(encoding="utf-8")
        updated = original

        for idx, block in enumerate(blocks, start=1):
            if not block.search:
                raise PatchApplicationError(f"Block #{idx} has an empty search section.")
            updated = self._replace_single_block(updated, block, idx)

        self.validate_syntax(target_path, updated)
        target_path.write_text(updated, encoding="utf-8")
        return self._build_patch_result(
            display_path or str(target_path),
            original,
            updated,
            hunks_applied=len(blocks),
        )

    def apply_unified_diff(
        self,
        target_path: Path,
        diff_text: str,
        *,
        display_path: str | None = None,
    ) -> PatchResult:
        if not target_path.exists():
            raise PatchApplicationError(f"Target file does not exist: {display_path or target_path}")

        original = target_path.read_text(encoding="utf-8")
        lines = original.splitlines(keepends=True)
        hunks = self._parse_unified_hunks(diff_text)
        if not hunks:
            raise PatchApplicationError("No valid unified diff hunks found.")

        offset = 0
        for hunk_idx, (old_start, hunk_lines) in enumerate(hunks, start=1):
            expected_old = [
                ln[1:] for ln in hunk_lines if ln.startswith(" ") or ln.startswith("-")
            ]
            replacement_new = [
                ln[1:] for ln in hunk_lines if ln.startswith(" ") or ln.startswith("+")
            ]

            approx_idx = max(0, old_start - 1 + offset)
            match_idx = self._locate_hunk(lines, expected_old, approx_idx)
            if match_idx is None:
                raise PatchApplicationError(
                    f"Unified diff hunk #{hunk_idx} failed to match near line {old_start}."
                )

            lines[match_idx : match_idx + len(expected_old)] = replacement_new
            offset += len(replacement_new) - len(expected_old)

        updated = "".join(lines)
        self.validate_syntax(target_path, updated)
        target_path.write_text(updated, encoding="utf-8")
        return self._build_patch_result(
            display_path or str(target_path),
            original,
            updated,
            hunks_applied=len(hunks),
        )

    def write_file_checked(
        self,
        target_path: Path,
        content: str,
        *,
        display_path: str | None = None,
    ) -> PatchResult:
        """Write full content only after passing syntax pre-check."""
        self.validate_syntax(target_path, content)
        original = target_path.read_text(encoding="utf-8") if target_path.exists() else ""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(content, encoding="utf-8")
        return self._build_patch_result(
            display_path or str(target_path),
            original,
            content,
            hunks_applied=1,
        )

    @staticmethod
    def validate_syntax(target_path: Path, content: str) -> None:
        """Reject edits that break structural syntax before writing to disk."""
        suffix = target_path.suffix.lower()
        if suffix == ".py":
            try:
                ast.parse(content, filename=str(target_path))
            except SyntaxError as exc:
                raise PatchApplicationError(
                    f"Python syntax pre-check failed at line {exc.lineno}: {exc.msg}"
                ) from exc
        elif suffix == ".json":
            try:
                json.loads(content)
            except json.JSONDecodeError as exc:
                raise PatchApplicationError(
                    f"JSON syntax pre-check failed at line {exc.lineno}: {exc.msg}"
                ) from exc
        elif suffix in {".yaml", ".yml"}:
            try:
                yaml.safe_load(content)
            except yaml.YAMLError as exc:
                raise PatchApplicationError(f"YAML syntax pre-check failed: {exc}") from exc

    @staticmethod
    def _replace_single_block(content: str, block: SearchReplaceBlock, block_idx: int) -> str:
        # Tier 1: exact substring match (must be unambiguous).
        exact_count = content.count(block.search)
        if exact_count == 1:
            return content.replace(block.search, block.replace, 1)
        if exact_count > 1:
            raise PatchApplicationError(
                f"Block #{block_idx} matched {exact_count} locations; add more surrounding context."
            )

        # Tier 2: line-normalized match ignoring trailing whitespace differences.
        src_lines = content.splitlines(keepends=True)
        search_lines = block.search.splitlines()
        replace_lines = block.replace.splitlines()
        norm_search = [ln.rstrip() for ln in search_lines]
        matches: list[int] = []

        span = len(search_lines)
        for i in range(0, len(src_lines) - span + 1):
            window = [src_lines[i + j].rstrip("\r\n").rstrip() for j in range(span)]
            if window == norm_search:
                matches.append(i)

        if len(matches) == 1:
            start = matches[0]
            eol = "\r\n" if src_lines[start].endswith("\r\n") else "\n"
            rendered = [ln + eol for ln in replace_lines]
            if not content.endswith("\n") and start + span == len(src_lines) and rendered:
                rendered[-1] = rendered[-1].rstrip("\r\n")
            src_lines[start : start + span] = rendered
            return "".join(src_lines)
        if len(matches) > 1:
            raise PatchApplicationError(
                f"Block #{block_idx} matched {len(matches)} normalized locations; add more context."
            )

        # Tier 3: indentation-shifted match for nested blocks.
        stripped_search = [ln.strip() for ln in search_lines]
        for i in range(0, len(src_lines) - span + 1):
            window_raw = [src_lines[i + j].rstrip("\r\n") for j in range(span)]
            if [ln.strip() for ln in window_raw] != stripped_search:
                continue
            # Infer uniform indentation delta from the first non-empty line.
            delta = _infer_indent_delta(window_raw, search_lines)
            if delta is not None:
                eol = "\r\n" if src_lines[i].endswith("\r\n") else "\n"
                adjusted = [_shift_indent(ln, delta) + eol for ln in replace_lines]
                src_lines[i : i + span] = adjusted
                return "".join(src_lines)

        raise PatchApplicationError(
            f"Block #{block_idx} search text was not found in target file."
        )

    @staticmethod
    def _parse_unified_hunks(diff_text: str) -> list[tuple[int, list[str]]]:
        hunks: list[tuple[int, list[str]]] = []
        current_start: int | None = None
        current_lines: list[str] = []

        for raw_line in diff_text.splitlines(keepends=True):
            header = _HUNK_HEADER_RE.match(raw_line)
            if header:
                if current_start is not None:
                    hunks.append((current_start, current_lines))
                current_start = int(header.group(1))
                current_lines = []
                continue
            if current_start is None:
                continue
            if raw_line.startswith((" ", "+", "-")):
                current_lines.append(raw_line)

        if current_start is not None:
            hunks.append((current_start, current_lines))
        return hunks

    @staticmethod
    def _locate_hunk(
        lines: list[str],
        expected_old: list[str],
        approx_idx: int,
        max_fuzz: int = 20,
    ) -> int | None:
        if not expected_old:
            return min(approx_idx, len(lines))
        norm_expected = [ln.rstrip("\r\n") for ln in expected_old]
        span = len(expected_old)

        for delta in range(0, max_fuzz + 1):
            for candidate in (approx_idx + delta, approx_idx - delta):
                if candidate < 0 or candidate + span > len(lines):
                    continue
                window = [lines[candidate + j].rstrip("\r\n") for j in range(span)]
                if window == norm_expected:
                    return candidate
        return None

    @staticmethod
    def _build_patch_result(
        display_path: str,
        original: str,
        updated: str,
        *,
        hunks_applied: int,
    ) -> PatchResult:
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{display_path}",
                tofile=f"b/{display_path}",
                n=3,
            )
        )
        added = sum(1 for ln in diff_lines if ln.startswith("+") and not ln.startswith("+++"))
        deleted = sum(1 for ln in diff_lines if ln.startswith("-") and not ln.startswith("---"))
        return PatchResult(
            file_path=display_path,
            hunks_applied=hunks_applied,
            lines_added=added,
            lines_deleted=deleted,
            unified_diff="".join(diff_lines),
        )


def _leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _infer_indent_delta(actual_lines: list[str], search_lines: list[str]) -> int | None:
    deltas: set[int] = set()
    for actual, search in zip(actual_lines, search_lines, strict=True):
        if not actual.strip() and not search.strip():
            continue
        deltas.add(_leading_spaces(actual) - _leading_spaces(search))
    return next(iter(deltas)) if len(deltas) == 1 else None


def _shift_indent(line: str, delta: int) -> str:
    if not line.strip():
        return ""
    if delta >= 0:
        return (" " * delta) + line
    trim = min(-delta, _leading_spaces(line))
    return line[trim:]
