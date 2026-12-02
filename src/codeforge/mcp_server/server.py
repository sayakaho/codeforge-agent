"""Official FastMCP protocol server exposing CodeForge's controlled sandbox tools."""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from codeforge.mcp_server.tools import SandboxToolkit


def create_fastmcp_server(toolkit: SandboxToolkit, server_name: str = "codeforge-sandbox") -> FastMCP:
    """Wrap a policy-enforced SandboxToolkit as a standard MCP Server (stdio / HTTP)."""
    mcp = FastMCP(server_name)

    @mcp.tool()
    async def get_repo_map(
        query: str = "",
        focus_files: list[str] | None = None,
        max_tokens: int = 2000,
    ) -> str:
        """Generate a PageRank-ranked repository symbol map within a token budget."""
        args: dict[str, Any] = {"max_tokens": max_tokens}
        if query:
            args["query"] = query
        if focus_files:
            args["focus_files"] = focus_files
        return await toolkit.execute("get_repo_map", args)

    @mcp.tool()
    async def search_symbols(query: str, limit: int = 30) -> str:
        """Search AST-indexed classes, functions, and methods."""
        return await toolkit.execute("search_symbols", {"query": query, "limit": limit})

    @mcp.tool()
    async def find_references(symbol_name: str, limit: int = 40) -> str:
        """Find cross-file references to a symbol."""
        return await toolkit.execute("find_references", {"symbol_name": symbol_name, "limit": limit})

    @mcp.tool()
    async def read_file_range(path: str, start_line: int = 1, end_line: int = 200) -> str:
        """Read a line-numbered slice of a file inside the sandboxed workspace."""
        return await toolkit.execute(
            "read_file_range",
            {"path": path, "start_line": start_line, "end_line": end_line},
        )

    @mcp.tool()
    async def grep_code(pattern: str, subdir: str = ".", max_matches: int = 60) -> str:
        """Search text or regex patterns across the workspace."""
        return await toolkit.execute(
            "grep_code",
            {"pattern": pattern, "subdir": subdir, "max_matches": max_matches},
        )

    @mcp.tool()
    async def apply_search_replace(path: str, blocks: list[dict[str, str]]) -> str:
        """Apply exact/indent-aligned SEARCH/REPLACE edits with syntax pre-check."""
        return await toolkit.execute("apply_search_replace", {"path": path, "blocks": blocks})

    @mcp.tool()
    async def apply_unified_diff(path: str, unified_diff: str) -> str:
        """Apply a unified diff patch with syntax pre-check."""
        return await toolkit.execute(
            "apply_unified_diff",
            {"path": path, "unified_diff": unified_diff},
        )

    @mcp.tool()
    async def write_file(path: str, content: str) -> str:
        """Create or overwrite a workspace file after policy and syntax checks."""
        return await toolkit.execute("write_file", {"path": path, "content": content})

    @mcp.tool()
    async def sandbox_exec(command: str, timeout_seconds: int = 45) -> str:
        """Execute a command inside the hardened Docker sandbox."""
        return await toolkit.execute(
            "sandbox_exec",
            {"command": command, "timeout_seconds": timeout_seconds},
        )

    @mcp.tool()
    async def run_tests(command: str, timeout_seconds: int = 60) -> str:
        """Run a test suite inside the sandbox and parse structured results."""
        return await toolkit.execute(
            "run_tests",
            {"command": command, "timeout_seconds": timeout_seconds},
        )

    @mcp.tool()
    async def checkpoint_manage(
        action: str,
        label: str = "",
        checkpoint_id: str = "",
    ) -> str:
        """Create, list, diff, or rollback zero-invasion shadow-git checkpoints."""
        args: dict[str, Any] = {"action": action}
        if label:
            args["label"] = label
        if checkpoint_id:
            args["checkpoint_id"] = checkpoint_id
        return await toolkit.execute("checkpoint_manage", args)

    return mcp
