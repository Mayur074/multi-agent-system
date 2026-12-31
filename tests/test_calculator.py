import time
from fractions import Fraction

import pytest

from mas.messages import ToolCall
from mas.tools import CalculatorError, calculator, evaluate, format_number


@pytest.mark.parametrize(
    ("expr", "shown"),
    [
        ("0.1 + 0.2", "0.3"),  # exact, not 0.30000000000000004
        ("7 / 3 * 3", "7"),
        ("(120 - 35) * 4 / 5", "68"),
        ("1/3", "0.333333333333 (exactly 1/3)"),
        ("1/8", "0.125"),
        ("-7/4", "-1.75"),
        ("2**-2", "0.25"),
        ("2**0.5", "1.41421356237 (approximate)"),
        ("sqrt(9/4)", "1.5"),
        ("sqrt(2)", "1.41421356237 (approximate)"),
        ("round(2.675, 2)", "2.68"),  # exact decimal; float round() gives 2.67
        ("round(2.5)", "2"),  # banker's rounding, like Python
        ("floor(-2.5) + ceil(2.1)", "0"),
        ("max(3, 4.5, 2) - min(1, 2)", "3.5"),
        ("abs(-3)", "3"),
        ("17 // 5", "3"),
        ("17 % 5", "2"),
        ("log10(1000)", "3 (approximate)"),
        ("log(8, 2)", "3 (approximate)"),
        ("pi * 2", "6.28318530718 (approximate)"),
        ("exp(0)", "1 (approximate)"),
        ("1.5 * 2**0.5 * 0", "0 (approximate)"),
        ("10**29", "1" + "0" * 29),
        ("10**30", "1.000000000000e+30 (an integer with 31 digits)"),
        ("2.0**10", "1024"),  # a float literal is read as its exact decimal value
    ],
)
def test_evaluates_and_formats(expr, shown):
    assert format_number(evaluate(expr)) == shown


@pytest.mark.parametrize(
    ("expr", "shown"),
    [
        ("15% * 80", "12"),
        ("15%", "0.15"),
        ("(20%)", "0.2"),
        ("80 * 12.5% + 1", "11"),
        ("15 % 4", "3"),  # with spaces it stays modulo
        ("15%4", "3"),
        ("$12.50 * 4", "50"),
        ("3 \u00d7 4 \u00f7 6", "2"),
        ("10 \u2212 4", "6"),
        ("2 + 2 =", "4"),
    ],
)
def test_human_notations(expr, shown):
    assert format_number(evaluate(expr)) == shown


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        ("2^3", "use \\*\\*"),
        ("1,200 * 3", "write 1200, not 1,200"),
        ("2 x 3", "use \\* for multiplication"),
        ("x", "use \\* for multiplication"),
        ("apples * 3", "unknown name 'apples'"),
        ("1/0", "division by zero"),
        ("5 // 0", "division by zero"),
        ("5 % 0", "modulo by zero"),
        ("0**-1", "zero to a negative power"),
        ("(-8)**(1/3)", "not a real number"),
        ("sqrt(-1)", "square root of a negative"),
        ("log(0)", "positive argument"),
        ("log(5, 1)", "base other than 1"),
        ("exp(1000)", "too large"),
        ("9**9**9", "exponent larger"),
        ("10**1000", "more than 1000 digits"),
        ("2.0**5000", "more than 1000 digits"),
        ("sqrt(2) * 10**400", "too large for a floating-point"),
        ("exp(700) * exp(700)", "not a finite number"),
        ("round(1.5, 0.5)", "whole number"),
        ("round(1, 2, 3)", "takes 1 to 2"),
        ("max()", "takes 1 to 50"),
        ("sqrt(x=4)", "keyword"),
        ("foo(1)", "unknown function"),
        ("__import__('os')", "unknown function"),
        ("(1).__class__", "unsupported syntax: Attribute"),
        ("[1, 2]", "unsupported syntax: List"),
        ("'a' * 3", "only numbers"),
        ("True + 1", "only numbers"),
        ("1j * 2", "only numbers"),
        ("3 < 4", "comparisons"),
        ("1 & 3", "not supported"),
        ("(", "could not parse"),
        ("   ", "empty"),
        ("1+" * 300 + "1", "longer than 500"),
        ("+".join(["1"] * 120), "more than 200 parts"),
    ],
)
def test_errors_say_what_to_do(expr, message):
    with pytest.raises(CalculatorError, match=message):
        evaluate(expr)


def test_exactness_is_kept_through_a_chain():
    # 1/3 seven times: floats drift, fractions don't.
    assert evaluate("+".join(["1/3"] * 3)) == 1
    assert evaluate("0.1 * 3") == Fraction(3, 10)
    assert isinstance(evaluate("1/3 + 0.5**0.5"), float)  # one irrational part makes it a float


def test_guards_return_quickly():
    for expr in ("9**9**9", "10**10**10", "(10**999)**999", "2**10000 * 2**10000"):
        start = time.perf_counter()
        with pytest.raises(CalculatorError):
            evaluate(expr)
        assert time.perf_counter() - start < 0.5, expr


def test_tool_results():
    ok = calculator.invoke(ToolCall(id="1", name="calculator", arguments={"expression": "6*7"}))
    assert ok.ok
    assert ok.content == "42"
    bad = calculator.invoke(ToolCall(id="2", name="calculator", arguments={"expression": "2^3"}))
    assert not bad.ok
    assert bad.error_type == "calculator_error"
    assert bad.content.startswith("Error: '^' is not a power operator")
    assert calculator.spec.parameters["required"] == ["expression"]
