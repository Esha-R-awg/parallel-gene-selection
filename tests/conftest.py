"""Shared test setup: make sure the C programs are built before any test runs."""
import os
import subprocess

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="session", autouse=True)
def _build_c_programs():
    subprocess.run(["make", "-C", ROOT], check=True, capture_output=True)
