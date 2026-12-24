import pytest

from agent_research.tools.calculate import CalculationFailure, calculate, known_numbers


@pytest.mark.parametrize("operation,inputs,output,statement", [
    ("multiply", ["12", "5"], "60", "12 × 5 = 60"),
    ("add", ["0.1", "0.2"], "0.3", "0.1 + 0.2 = 0.3"),
    ("subtract", ["5", "12"], "-7", "5 - 12 = -7"),
    ("divide", ["10", "4"], "2.5", "10 ÷ 4 = 2.5"),
    ("divide", ["1", "3"], "0.333333", "1 ÷ 3 ≈ 0.333333"),
    ("percent_change", ["50", "60"], "20", "Change from 50 to 60 = 20%"),
    ("multiply", ["1000", "1000"], "1000000", "1000 × 1000 = 1000000"),
])
def test_fixed_operations(operation, inputs, output, statement):
    result = calculate(operation, inputs)
    assert (result.output, result.statement) == (output, statement)


@pytest.mark.parametrize("operation,inputs", [
    ("divide", ["1", "0"]), ("percent_change", ["0", "5"]), ("divide", ["1", "2", "3"]), ("add", ["1"]),
    ("add", ["1", "NaN"]), ("add", ["1", "Infinity"]), ("add", ["1", "__import__('os')"]), ("add", ["1", "1e999"]),
    ("multiply", ["9" * 40, "2"]), ("eval", ["1", "2"]), ("add", ["1"] * 11),
])
def test_unsafe_or_impossible_calculations_are_refused(operation, inputs):
    with pytest.raises(CalculationFailure):
        calculate(operation, inputs)


def test_known_numbers_reads_grouped_and_decimal_values():
    assert {str(value) for value in known_numbers("It costs $1,200.50 for 12 seats, or 5%.")} == {"1200.50", "12", "5"}
