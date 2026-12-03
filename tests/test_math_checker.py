import pytest

from curiosity.eval.math_checker import check_response, extract_answer, is_equiv


@pytest.mark.parametrize(
    "text, expected, method",
    [
        ("so the answer is \\boxed{\\frac{3}{4}}.", "\\frac{3}{4}", "boxed"),
        ("first \\boxed{1} then \\boxed{2}", "2", "boxed"),
        ("nested \\boxed{\\sqrt{\\frac{1}{2}}}", "\\sqrt{\\frac{1}{2}}", "boxed"),
        ("Natalia sold 48+24 = 72 clips.\n#### 72", "72", "hash"),
        ("He has 3 apples and buys 4 more, so 7.", "7", "last_number"),
        ("no numbers here", None, "none"),
    ],
)
def test_extract(text, expected, method):
    assert extract_answer(text) == (expected, method)


def test_extract_strict_mode():
    assert extract_answer("the result is 7", allow_last_number=False) == (None, "none")


@pytest.mark.parametrize(
    "pred, ref",
    [
        ("1/2", "0.5"),
        ("\\frac{1}{2}", "0.5"),
        ("\\dfrac{1}{2}", "1/2"),
        ("1,000", "1000"),
        ("$5.00", "5"),
        ("12 apples", "12"),
        ("50\\%", "50"),
        ("x = 5", "5"),
        ("-3", "-3.0"),
        ("\\sqrt{4}", "2"),
        ("2^{3}", "8"),
        ("\\text{(B)}", "(B)"),
    ],
)
def test_equiv_true(pred, ref):
    assert is_equiv(pred, ref)


@pytest.mark.parametrize(
    "pred, ref",
    [
        ("3", "4"),
        ("0.33", "1/3"),
        ("1/2", "2"),
        ("-5", "5"),
        (None, "5"),
        ("", "5"),
        ("__import__('os')", "0"),
    ],
)
def test_equiv_false(pred, ref):
    assert not is_equiv(pred, ref)


def test_huge_exponent_is_rejected_not_hung():
    assert not is_equiv("9^{9^{9}}", "1")
    assert not is_equiv("2**99999", "1")


def test_check_response():
    assert check_response("Total: 48 + 24 = 72\n#### 72", "72")
    assert not check_response("I think it's \\boxed{70}", "72")
