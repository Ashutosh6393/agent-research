"""Fixed calculations on plain numbers. No expression or code is ever evaluated."""

import re
from collections.abc import Callable
from decimal import Context, Decimal, DecimalException, Inexact, localcontext
from functools import reduce
from operator import add, mul, sub, truediv
from typing import NamedTuple

NUMBER = re.compile(r"-?\d{1,20}(?:\.\d{1,10})?", re.ASCII)
WRITTEN_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", re.ASCII)
MAX_INPUTS = 10
OPERATIONS: dict[str, tuple[str, Callable[[Decimal, Decimal], Decimal]]] = {
    "add": ("+", add), "subtract": ("-", sub), "multiply": ("×", mul), "divide": ("÷", truediv),
    "percent_change": ("", lambda old, new: (new - old) / abs(old) * 100),
}


class CalculationFailure(ValueError):
    pass


class Calculation(NamedTuple):
    inputs: list[str]
    output: str
    expression: str
    statement: str


def known_numbers(text: str) -> set[Decimal]:
    return {Decimal(value.replace(",", "")) for value in WRITTEN_NUMBER.findall(text)}


def _plain(value: Decimal) -> str:
    text = format(value, "f")
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return "0" if text == "-0" else text


def calculate(operation: str, inputs: list[str], unit: str | None = None) -> Calculation:
    if operation not in OPERATIONS:
        raise CalculationFailure("calculation_not_supported")
    limit = MAX_INPUTS if operation in {"add", "multiply"} else 2
    if not 2 <= len(inputs) <= limit or not all(NUMBER.fullmatch(value) for value in inputs):
        raise CalculationFailure("calculation_input_invalid")
    symbol, apply = OPERATIONS[operation]
    values = [Decimal(value) for value in inputs]
    try:
        with localcontext(Context(prec=50)) as context:
            result = reduce(apply, values)
            rounded = bool(context.flags[Inexact])
            if rounded:
                # Six places read well. Keep six digits for values below one.
                result = (result.quantize(Decimal("0.000001")) if abs(result) >= 1
                          else Context(prec=6).create_decimal(result))
    except DecimalException:
        raise CalculationFailure("calculation_failed") from None
    shown, output = [_plain(value) for value in values], _plain(result)
    expression = f"Change from {shown[0]} to {shown[1]}" if operation == "percent_change" else f" {symbol} ".join(shown)
    suffix = "%" if operation == "percent_change" else f" {unit}" if unit else ""
    return Calculation(shown, output, expression, f"{expression} {'≈' if rounded else '='} {output}{suffix}")
