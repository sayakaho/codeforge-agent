"""Shared fixtures for offline CodeForge unit and end-to-end tests."""

from __future__ import annotations

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICY_FILE = PROJECT_ROOT / "configs" / "policy_strict.yaml"


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "sample_repo"
    (repo / "app").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    (repo / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "app" / "calculator.py").write_text(
        '''"""Simple pricing calculator with an intentional discount bug."""


class DiscountCalculator:
    def __init__(self, rate: float) -> None:
        self.rate = rate

    def apply(self, subtotal: float) -> float:
        # Intentional bug: adds discount instead of subtracting it.
        return round(subtotal * (1.0 + self.rate), 2)


def compute_invoice_total(items: list[float], discount_rate: float = 0.0) -> float:
    calc = DiscountCalculator(discount_rate)
    return calc.apply(sum(items))
''',
        encoding="utf-8",
    )
    (repo / "tests" / "test_calculator.py").write_text(
        """from app.calculator import compute_invoice_total


def test_discount_reduces_total() -> None:
    assert compute_invoice_total([100.0, 50.0], discount_rate=0.1) == 135.0


def test_zero_discount() -> None:
    assert compute_invoice_total([42.5], discount_rate=0.0) == 42.5
""",
        encoding="utf-8",
    )
    return repo
