"""Math answer extraction and comparison.

How it works, in words:
1. `extract_answer` pulls the final answer out of a response: the last `\\boxed{...}`
   if there is one, else the text after `####`, else (optionally) the last number.
2. `normalize` strips formatting that doesn't change the value: dollar signs, units,
   thousands commas, `\\text{}`, trailing periods, "x =" prefixes.
3. `is_equiv` says two answers match if their normalized strings are equal, or if
   both parse to numbers (fractions, decimals, simple LaTeX like `\\frac{1}{2}`) whose
   values agree to a relative tolerance of 1e-6. Parsing uses sympy, but only on
   strings that pass a strict character whitelist, so model output is never
   evaluated as arbitrary code.
"""

from __future__ import annotations

import re

import sympy

_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?|-?\.\d+")
_SAFE_EXPR_RE = re.compile(r"^(?:[0-9+\-*/().\s]|sqrt|pi)+$")
_MAX_EXPR_LEN = 60


def _last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}), with nested braces handled."""
    idx = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def extract_answer(text: str, allow_last_number: bool = True) -> tuple[str | None, str]:
    """Return (answer, method) where method is 'boxed', 'hash', 'last_number' or 'none'."""
    boxed = _last_boxed(text)
    if boxed is not None and boxed.strip():
        return boxed.strip(), "boxed"
    if "####" in text:
        tail = text.rsplit("####", 1)[1].strip()
        line = tail.splitlines()[0].strip() if tail else ""
        if line:
            return line, "hash"
    if allow_last_number:
        nums = _NUM_RE.findall(text)
        if nums:
            return nums[-1], "last_number"
    return None, "none"


def _replace_frac(s: str) -> str:
    # \frac{a}{b} -> (a)/(b), repeated for nesting; also \frac12 -> (1)/(2)
    pat = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
    while True:
        new = pat.sub(r"(\1)/(\2)", s)
        if new == s:
            break
        s = new
    s = re.sub(r"\\[dt]?frac(\d)(\d)", r"(\1)/(\2)", s)
    return s


def normalize(ans: str) -> str:
    s = ans.strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "")
    # "x = 5" -> "5" (only a simple left-hand side)
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s)
    s = s.rstrip(".").strip()
    # thousands separators: 1,000,000 -> 1000000
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    # trailing unit words: "12 apples" -> "12"
    m = re.fullmatch(r"(-?[\d.,/]+)\s*[a-zA-Z][a-zA-Z\s]*", s)
    if m:
        s = m.group(1).replace(",", "")
    s = _replace_frac(s)
    s = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    s = re.sub(r"\s+", "", s)
    return s


def _to_number(s: str) -> float | None:
    """Value of a normalized answer, or None if it isn't a safe numeric expression."""
    if not s or len(s) > _MAX_EXPR_LEN or not _SAFE_EXPR_RE.match(s):
        return None
    # Refuse big exponents (e.g. 9**9**9) so sympy can't hang.
    for m in re.finditer(r"\*\*", s):
        follow = re.match(r"\(?(\d{1,2})\)?(?!\d|\*\*)", s[m.end() :])
        if not follow:
            return None
    try:
        val = sympy.sympify(s, rational=True)
        if not val.is_number:
            return None
        return float(sympy.N(val))
    except (sympy.SympifyError, TypeError, ValueError, ZeroDivisionError, SyntaxError):
        return None


def is_equiv(pred: str | None, ref: str | None, rel_tol: float = 1e-6) -> bool:
    if pred is None or ref is None:
        return False
    a, b = normalize(pred), normalize(ref)
    if a == b and a != "":
        return True
    x, y = _to_number(a), _to_number(b)
    if x is None or y is None:
        return False
    return abs(x - y) <= rel_tol * max(1.0, abs(y))


def check_response(response: str, ref_answer: str) -> bool:
    """True if the answer extracted from `response` matches `ref_answer`."""
    pred, _ = extract_answer(response)
    return is_equiv(pred, ref_answer)
