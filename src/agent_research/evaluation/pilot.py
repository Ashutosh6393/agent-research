from decimal import Decimal

from agent_research.agent.state import SearchStrategy

PILOT_BUDGET_USD = Decimal("2")
STRATEGIES: tuple[SearchStrategy, ...] = ("broad", "parallel", "targeted")


def pilot_ceiling(case_count: int, model_cap: Decimal, search_cap: Decimal, max_searches: int, *,
                  strategies: tuple[SearchStrategy, ...] = STRATEGIES) -> Decimal:
    if (case_count < 1 or not 1 <= max_searches <= 15
            or not model_cap.is_finite() or not Decimal(0) < model_cap <= Decimal("0.50")
            or not search_cap.is_finite() or search_cap <= 0):
        raise ValueError("Use positive search and model limits within the per-report caps")
    searches_per_case = sum(1 if strategy == "broad" else max_searches for strategy in strategies)
    total = case_count * (len(strategies) * model_cap + searches_per_case * search_cap)
    if total > PILOT_BUDGET_USD:
        raise ValueError("The combined ceiling exceeds the approved $2 pilot budget")
    return total
