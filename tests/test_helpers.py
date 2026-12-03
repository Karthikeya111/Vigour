"""Pure-function tests: parsing, currency detection and budget allocation."""
import json

import pytest

from agents.planner_agent import _detect_currency, _estimate_days, _parse_budget_range
from tools.planner_tools import allocate_budget_and_packing


@pytest.mark.parametrize("text, expected", [
    ("$2000-$3000", 2500.0),
    ("$5,000", 5000.0),
    ("flexible", 2000.0),
])
def test_parse_budget_range(text, expected):
    assert _parse_budget_range(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("₹150,000", "INR (₹)"),
    ("€900", "EUR (€)"),
    ("$2000", "USD ($)"),
])
def test_detect_currency(text, expected):
    assert _detect_currency(text) == expected


@pytest.mark.parametrize("text, days", [
    ("August 5-12 (7 days)", 7),
    ("2 weeks in May", 14),
    ("sometime in spring", 7),
])
def test_estimate_days(text, days):
    assert _estimate_days(text) == days


@pytest.mark.parametrize("trip_type", ["beach", "mountain", "city", "adventure", "mixed"])
def test_budget_breakdown_adds_up(trip_type):
    result = json.loads(allocate_budget_and_packing.invoke({
        "destination": "Bali", "num_days": 5, "num_travelers": 2,
        "total_budget_usd": 1000, "trip_type": trip_type,
    }))
    assert sum(c["trip_total"] for c in result["budget_breakdown"].values()) == pytest.approx(1000)
    assert result["trip_summary"]["per_person_daily_usd"] == 100
