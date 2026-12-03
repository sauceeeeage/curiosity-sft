import numpy as np

from curiosity.data.kodcode import (
    imported_names,
    make_prompt,
    required_signature,
    third_party_imports,
)

INFO = np.array([
    {"function_name": "add", "function_declaration": "def add(a, b):", "docstring": "",
     "parameter_list": "(a, b)"},
    {"function_name": "sub", "function_declaration": "def sub(a, b):", "docstring": "",
     "parameter_list": "(a, b)"},
])


def test_imported_names():
    assert imported_names("from solution import add, sub\n") == ["add", "sub"]
    assert imported_names("from solution import (add,\n") == ["add"]
    assert imported_names("from solution import *") == ["*"]
    assert imported_names("import pytest\n") is None


def test_required_signature():
    assert required_signature("from solution import add", INFO) == "`def add(a, b):`"
    assert required_signature("from solution import *", INFO) == "`def add(a, b):`, `def sub(a, b):`"
    assert required_signature("from solution import Stack", INFO) == "`Stack`"
    assert required_signature("from solution import add", None) == "`add`"
    assert required_signature("def test(): pass", INFO) is None


def test_third_party_detection():
    assert third_party_imports("import os, re\nfrom collections import deque\nimport pytest") == set()
    assert third_party_imports("import numpy as np\nfrom pandas import DataFrame") == {"numpy", "pandas"}
    assert third_party_imports("from solution import f") == set()
    assert third_party_imports("def f(:") is None


def test_prompt_mentions_signature():
    p = make_prompt("Add two numbers.", "`def add(a, b):`")
    assert "def add(a, b):" in p and p.startswith("Add two numbers.")
