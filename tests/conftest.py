import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import asistan_core as core  # noqa: E402
import cpp_harness  # noqa: E402


@pytest.fixture(scope="session")
def model():
    return core.Model.load()


@pytest.fixture(scope="session")
def build_dir(tmp_path_factory):
    if cpp_harness.find_compiler() is None:
        pytest.skip("ATLANDI: g++ bulunamadı, C++ testi çalıştırılmadı")
    return tmp_path_factory.mktemp("cpp")


@pytest.fixture(scope="session")
def parity_binary(build_dir):
    return cpp_harness.build_parity(build_dir)


@pytest.fixture(scope="session")
def ino_binary(build_dir):
    return cpp_harness.build_ino(build_dir)
