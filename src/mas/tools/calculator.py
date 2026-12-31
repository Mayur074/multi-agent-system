"""A safe arithmetic calculator tool with exact rational arithmetic.

The expression is parsed with `ast` and evaluated by walking the tree, so only
numbers, arithmetic operators, parentheses and a short list of functions are
possible; nothing is ever passed to `eval`. Arithmetic is done on `Fraction`s,
so ``0.1 + 0.2`` is exactly ``0.3`` and ``7 / 3 * 3`` is exactly ``7``. That
matters for GSM8K, where answers are integers and a float rounding error
(``0.30000000000000004``) shows up in the final answer as a wrong number.
Irrational functions (sqrt, log, exp) and fractional powers fall back to
floats, and the result says when it is approximate.

Mistakes small models make are answered with a message that says what to send
instead: ``2^3`` (``^`` is XOR in Python), ``1,200`` (a tuple in Python),
``x`` for multiplication. Two notations are accepted because their meaning is
unambiguous: ``15%`` directly after a number means divide by 100, and the
Unicode multiplication, division and minus signs are read as ``*``, ``/`` and ``-``.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from typing import Annotated

from pydantic import Field

from mas.errors import ToolError
from mas.tools.base import tool

Number = Fraction | float

MAX_EXPRESSION_CHARS = 500
MAX_NODES = 200
# Bounds that stop "9**9**9" from tying up the process: exponent size, and the
# number of digits a result may have.
MAX_EXPONENT = 10_000
MAX_DIGITS = 1_000

# Multiplication sign, middle dot, division sign, minus sign, en dash.
_UNICODE = str.maketrans(
    {"\u00d7": "*", "\u00b7": "*", "\u00f7": "/", "\u2212": "-", "\u2013": "-"}
)
# "15%" directly after a number, followed by the end, a closing bracket, a comma,
# whitespace, or an operator that can't start an operand. "15 % 4" (spaces) stays modulo.
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?|\.\d+)%(?=$|[\s),*/+])")
_CURRENCY_RE = re.compile(r"[$€£](?=\s*[\d.(])")
_TIMES_X_RE = re.compile(r"[\d)]\s*[xX]\s*[\d(]")
# Integers longer than this are shown in scientific notation, with the digit count.
MAX_PLAIN_DIGITS = 30


class CalculatorError(ValueError):
    """The expression can't be evaluated; the message says why and what to do instead."""


def _check_digits(x: Fraction) -> Fraction:
    for part in (x.numerator, x.denominator):
        # bit_length * log10(2) bounds the digit count without converting to str.
        if abs(part).bit_length() * 0.30103 > MAX_DIGITS:
            raise CalculatorError(f"result has more than {MAX_DIGITS} digits")
    return x


def _to_float(x: Number) -> float:
    try:
        return float(x)
    except OverflowError:
        raise CalculatorError("number too large for a floating-point function") from None


def _pow(a: Number, b: Number) -> Number:
    if isinstance(b, Fraction) and b.denominator == 1:
        if abs(b.numerator) > MAX_EXPONENT:
            raise CalculatorError(f"exponent larger than {MAX_EXPONENT}")
        if isinstance(a, Fraction):
            if a == 0 and b < 0:
                raise CalculatorError("zero to a negative power is undefined (division by zero)")
            # log10(|a|) * b bounds the digit count before computing anything big.
            size = max(abs(a.numerator), abs(a.denominator), 1)
            if math.log10(size) * abs(b.numerator) > MAX_DIGITS:
                raise CalculatorError(f"result has more than {MAX_DIGITS} digits")
            return _check_digits(a ** int(b))
    fa, fb = _to_float(a), _to_float(b)
    if fa < 0 and not float(fb).is_integer():
        raise CalculatorError("a negative number to a fractional power is not a real number")
    try:
        return _finite(math.pow(fa, fb))
    except (OverflowError, ValueError):
        raise CalculatorError("result too large") from None


def _div(a: Number, b: Number) -> Number:
    if b == 0:
        raise CalculatorError("division by zero")
    return a / b


def _floordiv(a: Number, b: Number) -> Number:
    if b == 0:
        raise CalculatorError("division by zero")
    return Fraction(a // b) if isinstance(a, Fraction) and isinstance(b, Fraction) else a // b


def _mod(a: Number, b: Number) -> Number:
    if b == 0:
        raise CalculatorError("modulo by zero")
    return a % b


def _finite(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        raise CalculatorError("result is not a finite number")
    return x


_BINOPS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _div,
    ast.FloorDiv: _floordiv,
    ast.Mod: _mod,
    ast.Pow: _pow,
}


def _sqrt(x: Number) -> Number:
    if x < 0:
        raise CalculatorError("square root of a negative number")
    if isinstance(x, Fraction):
        n, d = math.isqrt(x.numerator), math.isqrt(x.denominator)
        if n * n == x.numerator and d * d == x.denominator:
            return Fraction(n, d)  # exact for perfect squares, e.g. sqrt(9/4) = 3/2
    return math.sqrt(_to_float(x))


def _log(x: Number, base: Number | None = None) -> float:
    if x <= 0 or (base is not None and (base <= 0 or base == 1)):
        raise CalculatorError("log needs a positive argument and a positive base other than 1")
    return math.log(_to_float(x)) if base is None else math.log(_to_float(x), _to_float(base))


def _round(x: Number, ndigits: Number = Fraction(0)) -> Number:
    if not (isinstance(ndigits, Fraction) and ndigits.denominator == 1):
        raise CalculatorError("round's second argument must be a whole number of digits")
    # Fraction rounding is exact and uses banker's rounding like Python's round().
    if isinstance(x, Fraction):
        return Fraction(round(x, int(ndigits)))
    return round(x, int(ndigits))


def _exp(x: Number) -> float:
    try:
        return _finite(math.exp(_to_float(x)))
    except OverflowError:
        raise CalculatorError("result too large") from None


def _floor(x: Number) -> Fraction:
    return Fraction(math.floor(x))


def _ceil(x: Number) -> Fraction:
    return Fraction(math.ceil(x))


def _abs(x: Number) -> Number:
    return abs(x)


def _min(*xs: Number) -> Number:
    if not xs:
        raise CalculatorError("min needs at least one argument")
    return min(xs)


def _max(*xs: Number) -> Number:
    if not xs:
        raise CalculatorError("max needs at least one argument")
    return max(xs)


_FUNCS: dict[str, tuple[Callable[..., Number], int, int]] = {
    # name: (function, min args, max args)
    "abs": (_abs, 1, 1),
    "sqrt": (_sqrt, 1, 1),
    "round": (_round, 1, 2),
    "floor": (_floor, 1, 1),
    "ceil": (_ceil, 1, 1),
    "min": (_min, 1, 50),
    "max": (_max, 1, 50),
    "log": (_log, 1, 2),
    "log10": (lambda x: _log(x, Fraction(10)), 1, 1),
    "exp": (_exp, 1, 1),
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}


def _preprocess(expr: str) -> str:
    s = expr.translate(_UNICODE).strip()
    s = _CURRENCY_RE.sub("", s)
    s = _PERCENT_RE.sub(r"(\1/100)", s)
    if s.endswith("="):
        s = s[:-1].rstrip()
    return s


def _eval(node: ast.AST) -> Number:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CalculatorError(f"only numbers are allowed, got {v!r}")
        # Fraction(repr(0.1)) is exactly 1/10; Fraction(0.1) would be the binary float.
        return Fraction(v) if isinstance(v, int) else Fraction(repr(v))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.BitXor):
            raise CalculatorError("'^' is not a power operator here; use ** (e.g. 2**3)")
        fn = _BINOPS.get(type(node.op))
        if fn is None:
            raise CalculatorError(f"operator {type(node.op).__name__} is not supported")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(left, Fraction) != isinstance(right, Fraction):
            left, right = _to_float(left), _to_float(right)
        out = fn(left, right)
        return _check_digits(out) if isinstance(out, Fraction) else _finite(out)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            names = ", ".join(sorted(_FUNCS))
            raise CalculatorError(f"unknown function; available: {names}")
        if node.keywords:
            raise CalculatorError("keyword arguments are not supported")
        fn, lo, hi = _FUNCS[node.func.id]
        if not lo <= len(node.args) <= hi:
            raise CalculatorError(f"{node.func.id} takes {lo} to {hi} argument(s)")
        return fn(*(_eval(a) for a in node.args))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        if node.id in {"x", "X"}:
            raise CalculatorError("use * for multiplication, not x")
        raise CalculatorError(
            f"unknown name {node.id!r}; the calculator takes numbers only, not variables or units"
        )
    if isinstance(node, ast.Tuple):
        raise CalculatorError(
            "commas are not allowed outside function calls; write 1200, not 1,200, "
            "and send one expression per call"
        )
    if isinstance(node, ast.Compare):
        raise CalculatorError("comparisons are not supported; send an arithmetic expression")
    raise CalculatorError(f"unsupported syntax: {type(node).__name__}")


def evaluate(expr: str) -> Number:
    """Evaluate an arithmetic expression. Raises `CalculatorError` with a usable message."""
    if len(expr) > MAX_EXPRESSION_CHARS:
        raise CalculatorError(f"expression longer than {MAX_EXPRESSION_CHARS} characters")
    s = _preprocess(expr)
    if not s:
        raise CalculatorError("empty expression")
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as exc:
        if _TIMES_X_RE.search(s):
            raise CalculatorError("use * for multiplication, not x") from None
        raise CalculatorError(f"could not parse {s!r}: {exc.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalculatorError(f"expression has more than {MAX_NODES} parts; split it up")
    return _eval(tree)


def format_number(x: Number) -> str:
    """Integers in full; exact fractions as a 12-digit decimal plus the fraction; floats
    to 12 significant digits, marked approximate."""
    if isinstance(x, Fraction):
        if x.denominator == 1:
            n = x.numerator
            if len(str(abs(n))) <= MAX_PLAIN_DIGITS:
                return str(n)
            return f"{format(Decimal(n), '.12e')} (an integer with {len(str(abs(n)))} digits)"
        # Terminating decimals (denominator 2^a 5^b) are printed exactly when short.
        d = x.denominator
        for p in (2, 5):
            while d % p == 0:
                d //= p
        if d == 1:
            text = _exact_decimal(x)
            if len(text) <= 24:
                return text
        return f"{float(x):.12g} (exactly {x.numerator}/{x.denominator})"
    text = f"{x:.12g}"
    return f"{text} (approximate)"


def _exact_decimal(x: Fraction) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    whole, rest = divmod(x.numerator, x.denominator)
    digits = []
    while rest:
        rest *= 10
        q, rest = divmod(rest, x.denominator)
        digits.append(str(q))
    return f"{sign}{whole}." + "".join(digits) if digits else f"{sign}{whole}"


@tool
def calculator(expression: Annotated[str, Field(min_length=1, max_length=500)]) -> str:
    """Evaluate an arithmetic expression exactly. Supports + - * / // % ** and parentheses,
    sqrt, abs, round, floor, ceil, min, max, log, log10, exp, and the constants pi and e.

    Args:
        expression: One expression, e.g. "(120 - 35) * 4 / 5" or "15% * 80".
    """
    try:
        return format_number(evaluate(expression))
    except CalculatorError as exc:
        raise ToolError("calculator_error", str(exc)) from None
