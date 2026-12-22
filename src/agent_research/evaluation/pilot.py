from decimal import Decimal

PILOT_BUDGET_USD = Decimal("2")


def pilot_ceiling(case_count: int, model_cap: Decimal, search_cap: Decimal, max_searches: int) -> Decimal:
    if (case_count < 1 or not 1 <= max_searches <= 15
            or not model_cap.is_finite() or not Decimal(0) < model_cap <= Decimal("0.50")
            or not search_cap.is_finite() or search_cap <= 0):
        raise ValueError("Use positive search and model limits within the per-report caps")
    total = case_count * (3 * model_cap + (1 + 2 * max_searches) * search_cap)
    if total > PILOT_BUDGET_USD:
        raise ValueError("The combined ceiling exceeds the approved $2 pilot budget")
    return total
