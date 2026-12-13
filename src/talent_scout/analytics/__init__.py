"""Deterministic market analytics for TalentScout."""

from talent_scout.analytics.aggregation import (
    analyze_market,
)
from talent_scout.analytics.compensation import (
    analyze_compensation,
)
from talent_scout.analytics.demand import (
    analyze_demand,
)

__all__ = [
    "analyze_market",
    "analyze_compensation",
    "analyze_demand",
]
