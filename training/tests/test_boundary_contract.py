"""Boundary contract test: asserts icecream_rl never imports icecream._core internals."""

from __future__ import annotations

import ast
import os
import pytest


def test_no_private_core_imports():
    """Verify icecream_rl imports only public API and icecream.oracle, never _core."""
    src_dir = os.path.join(os.path.dirname(__file__), "..", "src", "icecream_rl")
    violations = []

    for root, _, files in os.walk(src_dir):
        for f in files:
            if not f.endswith(".py"):
                continue
            path = os.path.join(root, f)
            with open(path, "r", encoding="utf-8") as py_file:
                tree = ast.parse(py_file.read(), filename=path)

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "_core" in alias.name:
                            violations.append((f, alias.name))
                elif isinstance(node, ast.ImportFrom):
                    if node.module and "_core" in node.module:
                        violations.append((f, node.module))

    # Note: If any utility in obs imported _core directly, it should be moved or imported from public
    assert not violations, f"Found forbidden imports of icecream._core in: {violations}"
