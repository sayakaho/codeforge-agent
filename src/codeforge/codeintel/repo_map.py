"""AST & multi-language symbol indexer with Personalized PageRank RepoMap generation."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_IGNORED_DIRS = {
    ".git",
    ".codeforge_data",
    ".codeforge-git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

_SOURCE_EXTENSIONS = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs"}
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")

_GENERIC_DEF_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("class", re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_]\w*)")),
    ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_]\w*)")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*\s*\([^)]*\))")),
    ("struct", re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait)\s+([A-Za-z_]\w*)")),
    ("fn", re.compile(r"^\s*(?:pub\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*\s*\([^)]*\))")),
    ("func", re.compile(r"^\s*func\s+(?:\([^)]+\)\s+)?([A-Za-z_]\w*\s*\([^)]*\))")),
]


@dataclass
class SymbolDefinition:
    file_path: str
    name: str
    kind: str
    signature: str
    line: int
    end_line: int
    parent: str | None = None


@dataclass
class SymbolReference:
    file_path: str
    line: int
    snippet: str


@dataclass
class IndexedFile:
    rel_path: str
    line_count: int
    definitions: list[SymbolDefinition] = field(default_factory=list)
    imports: set[str] = field(default_factory=set)
    identifiers: set[str] = field(default_factory=set)


class RepoIndexer:
    """Indexes repository symbols and ranks files via Personalized PageRank."""

    def __init__(self, workspace_root: str | Path, max_file_bytes: int = 512_000) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.max_file_bytes = max_file_bytes
        self._files: dict[str, IndexedFile] = {}
        self._symbol_to_files: dict[str, set[str]] = defaultdict(set)

    def build_index(self) -> dict[str, int]:
        """Scan workspace source files and refresh the in-memory symbol graph."""
        self._files.clear()
        self._symbol_to_files.clear()

        total_defs = 0
        for path in self._iter_source_files():
            rel = path.relative_to(self.workspace_root).as_posix()
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            indexed = self._index_file(rel, path.suffix, content)
            self._files[rel] = indexed
            total_defs += len(indexed.definitions)
            for sym in indexed.definitions:
                self._symbol_to_files[sym.name].add(rel)

        return {
            "files_indexed": len(self._files),
            "symbols_indexed": total_defs,
        }

    def render_repo_map(
        self,
        *,
        max_tokens: int = 2400,
        focus_files: list[str] | None = None,
        query: str | None = None,
    ) -> str:
        """Render a token-budgeted symbol map ordered by Personalized PageRank."""
        if not self._files:
            self.build_index()

        ranks = self._compute_pagerank(focus_files=focus_files or [], query=query or "")
        ordered_paths = sorted(
            self._files.keys(),
            key=lambda p: (-ranks.get(p, 0.0), p),
        )

        max_chars = max_tokens * 4
        lines: list[str] = [
            f"# Repository Symbol Map ({len(self._files)} source files indexed)",
        ]
        used_chars = len(lines[0])

        for rel in ordered_paths:
            entry = self._files[rel]
            header = f"\n{rel} (lines={entry.line_count}, rank={ranks.get(rel, 0.0):.3f}):"
            if used_chars + len(header) > max_chars:
                lines.append("\n... [RepoMap truncated to token budget]")
                break
            lines.append(header)
            used_chars += len(header)

            if not entry.definitions:
                continue
            for sym in entry.definitions:
                prefix = "    " if sym.parent else "  "
                row = f"{prefix}L{sym.line}: {sym.signature}"
                if used_chars + len(row) + 1 > max_chars:
                    lines.append("  ...")
                    return "\n".join(lines)
                lines.append(row)
                used_chars += len(row) + 1

        return "\n".join(lines)

    def search_symbols(self, query: str, limit: int = 30) -> list[SymbolDefinition]:
        """Search symbol names and signatures case-insensitively."""
        if not self._files:
            self.build_index()
        needle = query.strip().lower()
        if not needle:
            return []

        scored: list[tuple[int, SymbolDefinition]] = []
        for entry in self._files.values():
            for sym in entry.definitions:
                name_l = sym.name.lower()
                sig_l = sym.signature.lower()
                if name_l == needle:
                    score = 100
                elif name_l.startswith(needle):
                    score = 80
                elif needle in name_l:
                    score = 60
                elif needle in sig_l:
                    score = 40
                else:
                    continue
                scored.append((score, sym))

        scored.sort(key=lambda item: (-item[0], item[1].file_path, item[1].line))
        return [sym for _, sym in scored[:limit]]

    def find_references(self, symbol_name: str, limit: int = 40) -> list[SymbolReference]:
        """Locate identifier occurrences across indexed repository files."""
        if not self._files:
            self.build_index()
        pattern = re.compile(rf"\b{re.escape(symbol_name)}\b")
        refs: list[SymbolReference] = []

        for rel in sorted(self._files.keys()):
            if symbol_name not in self._files[rel].identifiers:
                continue
            full_path = self.workspace_root / rel
            try:
                content = full_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(content.splitlines(), start=1):
                if pattern.search(line):
                    refs.append(
                        SymbolReference(
                            file_path=rel,
                            line=idx,
                            snippet=line.strip()[:160],
                        )
                    )
                    if len(refs) >= limit:
                        return refs
        return refs

    def _iter_source_files(self) -> list[Path]:
        result: list[Path] = []
        for path in self.workspace_root.rglob("*"):
            if any(part in _IGNORED_DIRS for part in path.parts):
                continue
            if not path.is_file() or path.suffix not in _SOURCE_EXTENSIONS:
                continue
            try:
                if path.stat().st_size > self.max_file_bytes:
                    continue
            except OSError:
                continue
            result.append(path)
        return sorted(result)

    def _index_file(self, rel_path: str, suffix: str, content: str) -> IndexedFile:
        line_count = content.count("\n") + 1
        identifiers = set(_IDENT_RE.findall(content))
        if suffix == ".py":
            defs, imports = self._extract_python_ast(rel_path, content)
        else:
            defs, imports = self._extract_generic(rel_path, content)
        return IndexedFile(
            rel_path=rel_path,
            line_count=line_count,
            definitions=defs,
            imports=imports,
            identifiers=identifiers,
        )

    @staticmethod
    def _extract_python_ast(rel_path: str, content: str) -> tuple[list[SymbolDefinition], set[str]]:
        defs: list[SymbolDefinition] = []
        imports: set[str] = set()
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return RepoIndexer._extract_generic(rel_path, content)

        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
                for alias in node.names:
                    imports.add(alias.name)
            elif isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b) for b in node.bases]
                base_str = f"({', '.join(bases)})" if bases else ""
                defs.append(
                    SymbolDefinition(
                        file_path=rel_path,
                        name=node.name,
                        kind="class",
                        signature=f"class {node.name}{base_str}",
                        line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                    )
                )
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        defs.append(
                            SymbolDefinition(
                                file_path=rel_path,
                                name=child.name,
                                kind="method",
                                signature=_format_py_func_sig(child),
                                line=child.lineno,
                                end_line=child.end_lineno or child.lineno,
                                parent=node.name,
                            )
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defs.append(
                    SymbolDefinition(
                        file_path=rel_path,
                        name=node.name,
                        kind="function",
                        signature=_format_py_func_sig(node),
                        line=node.lineno,
                        end_line=node.end_lineno or node.lineno,
                    )
                )
        return defs, imports

    @staticmethod
    def _extract_generic(rel_path: str, content: str) -> tuple[list[SymbolDefinition], set[str]]:
        defs: list[SymbolDefinition] = []
        imports: set[str] = set()
        for idx, line in enumerate(content.splitlines(), start=1):
            for kind, pat in _GENERIC_DEF_PATTERNS:
                m = pat.match(line)
                if m:
                    sig = m.group(1).strip()
                    name = sig.split("(", maxsplit=1)[0].strip()
                    defs.append(
                        SymbolDefinition(
                            file_path=rel_path,
                            name=name,
                            kind=kind,
                            signature=f"{kind} {sig}",
                            line=idx,
                            end_line=idx,
                        )
                    )
                    break
        return defs, imports

    def _compute_pagerank(
        self,
        *,
        focus_files: list[str],
        query: str,
        damping: float = 0.85,
        iterations: int = 20,
    ) -> dict[str, float]:
        nodes = list(self._files.keys())
        n = len(nodes)
        if n == 0:
            return {}

        # Build directed edges: referrer_file -> defining_file weighted by shared referenced symbols.
        out_edges: dict[str, dict[str, float]] = {p: defaultdict(float) for p in nodes}
        for src_path, src_entry in self._files.items():
            for ident in src_entry.identifiers:
                targets = self._symbol_to_files.get(ident)
                if not targets:
                    continue
                weight = 1.0 / max(1, len(targets))
                for dst_path in targets:
                    if dst_path != src_path:
                        out_edges[src_path][dst_path] += weight

        query_terms = {t.lower() for t in _IDENT_RE.findall(query)}
        focus_set = set(focus_files)

        personalization: dict[str, float] = {}
        for path in nodes:
            base = 1.0
            if path in focus_set:
                base += 8.0
            if query_terms:
                path_l = path.lower()
                hits = sum(1 for t in query_terms if t in path_l)
                sym_hits = sum(
                    1
                    for sym in self._files[path].definitions
                    if sym.name.lower() in query_terms
                )
                base += 2.0 * hits + 3.0 * sym_hits
            personalization[path] = base

        total_p = sum(personalization.values()) or 1.0
        for path in nodes:
            personalization[path] /= total_p

        ranks = dict(personalization)
        for _ in range(iterations):
            new_ranks = {p: (1.0 - damping) * personalization[p] for p in nodes}
            dangling_mass = 0.0
            for src in nodes:
                edges = out_edges[src]
                total_w = sum(edges.values())
                if total_w <= 0.0:
                    dangling_mass += ranks[src]
                    continue
                for dst, w in edges.items():
                    new_ranks[dst] += damping * ranks[src] * (w / total_w)

            if dangling_mass > 0.0:
                for p in nodes:
                    new_ranks[p] += damping * dangling_mass * personalization[p]
            ranks = new_ranks

        return ranks


def _format_py_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args}){ret}"
