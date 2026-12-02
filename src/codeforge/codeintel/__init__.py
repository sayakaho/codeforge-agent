"""AST-backed symbol graph indexing, PageRank RepoMap, and syntax-checked incremental patching."""

from codeforge.codeintel.patch_engine import PatchEngine, PatchResult, SearchReplaceBlock
from codeforge.codeintel.repo_map import RepoIndexer, SymbolDefinition, SymbolReference

__all__ = [
    "PatchEngine",
    "PatchResult",
    "RepoIndexer",
    "SearchReplaceBlock",
    "SymbolDefinition",
    "SymbolReference",
]
