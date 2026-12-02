"""Tests for AST PageRank RepoIndexer and syntax-checked PatchEngine."""

from __future__ import annotations

from pathlib import Path

import pytest

from codeforge.codeintel.patch_engine import PatchEngine, SearchReplaceBlock
from codeforge.codeintel.repo_map import RepoIndexer
from codeforge.exceptions import PatchApplicationError


def test_repo_indexer_ast_symbols_and_pagerank_map(sample_repo: Path) -> None:
    indexer = RepoIndexer(sample_repo)
    stats = indexer.build_index()
    assert stats["files_indexed"] >= 2
    assert stats["symbols_indexed"] >= 4

    matches = indexer.search_symbols("DiscountCalculator")
    assert len(matches) == 1
    assert matches[0].file_path == "app/calculator.py"

    refs = indexer.find_references("compute_invoice_total")
    assert any(r.file_path == "tests/test_calculator.py" for r in refs)

    repo_map = indexer.render_repo_map(max_tokens=1000, query="DiscountCalculator invoice")
    assert "app/calculator.py" in repo_map
    assert "def apply(self, subtotal: float) -> float" in repo_map


def test_patch_engine_search_replace_and_syntax_precheck(sample_repo: Path) -> None:
    engine = PatchEngine()
    target = sample_repo / "app" / "calculator.py"

    # Syntax-breaking patch must be atomically rejected without mutating the file.
    original_before = target.read_text(encoding="utf-8")
    with pytest.raises(PatchApplicationError, match="syntax pre-check"):
        engine.apply_search_replace(
            target,
            [
                SearchReplaceBlock(
                    search="return round(subtotal * (1.0 + self.rate), 2)",
                    replace="return round(subtotal * (1.0 - self.rate, 2",
                )
            ],
        )
    assert target.read_text(encoding="utf-8") == original_before

    # Valid surgical patch succeeds and returns unified diff stats.
    res = engine.apply_search_replace(
        target,
        [
            SearchReplaceBlock(
                search="return round(subtotal * (1.0 + self.rate), 2)",
                replace="return round(subtotal * (1.0 - self.rate), 2)",
            )
        ],
        display_path="app/calculator.py",
    )
    assert res.hunks_applied == 1
    assert res.lines_added == 1
    assert res.lines_deleted == 1
    assert "1.0 - self.rate" in target.read_text(encoding="utf-8")
