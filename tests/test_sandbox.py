import time

from curiosity.eval.sandbox import extract_code, network_isolation_available, run_tests

TESTS = """
from solution import add

def test_small():
    assert add(1, 2) == 3

def test_neg():
    assert add(-1, -1) == -2
"""


def test_extract_code():
    reply = "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
    assert extract_code(reply).strip() == "def add(a, b):\n    return a + b"
    assert extract_code("def f(): pass") == "def f(): pass"
    assert extract_code("```\nx = 1\n```").strip() == "x = 1"


def test_correct_solution_passes():
    r = run_tests("def add(a, b):\n    return a + b\n", TESTS)
    assert r.passed and r.status == "pass"


def test_wrong_solution_fails():
    r = run_tests("def add(a, b):\n    return a - b\n", TESTS)
    assert not r.passed and r.status == "fail"


def test_syntax_error_fails():
    r = run_tests("def add(a, b) return a + b\n", TESTS)
    assert not r.passed


def test_missing_function_fails():
    r = run_tests("def plus(a, b):\n    return a + b\n", TESTS)
    assert not r.passed


def test_infinite_loop_times_out():
    t = time.time()
    r = run_tests("def add(a, b):\n    while True:\n        pass\n", TESTS, timeout_s=3)
    assert not r.passed and r.status == "timeout"
    assert time.time() - t < 10


def test_memory_bomb_fails():
    code = "def add(a, b):\n    x = bytearray(8 * 1024**3)\n    return a + b\n"
    r = run_tests(code, TESTS, mem_mb=1024)
    assert not r.passed


def test_no_network():
    if not network_isolation_available():
        return
    code = (
        "import socket\n"
        "def add(a, b):\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "    return a + b\n"
    )
    r = run_tests(code, TESTS)
    assert not r.passed


def test_runs_outside_repo():
    code = "import os\ndef add(a, b):\n    assert 'curiosity-sft' not in os.getcwd()\n    return a + b\n"
    r = run_tests(code, TESTS)
    assert r.passed
