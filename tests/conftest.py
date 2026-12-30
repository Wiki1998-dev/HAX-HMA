import os
import shutil
import pytest


@pytest.fixture(scope="session")
def c_compiler():
    """Accept GCC, Clang or a Zig executable supplied through CC."""
    for name in (os.environ.get("CC"), "cc", "gcc", "clang", "zig"):
        path = shutil.which(name) if name else None
        if path:
            return [path, "cc"] if os.path.basename(path).lower() in ("zig", "zig.exe") else [path]
    pytest.skip("needs a C compiler")


def pytest_addoption(parser):
    parser.addoption("--snax-sim", action="store_true", default=False,
                     help="Run tests that require Verilator SNAX simulation")
    parser.addoption("--tolerance", type=float, default=1e-3,
                     help="Numerical tolerance for embedded vs reference comparison")

def pytest_configure(config):
    config.addinivalue_line("markers", "snax: needs the Verilator SNAX simulation (--snax-sim)")
    config.addinivalue_line("markers", "integration: spans several phases of the XAI pipeline")

def pytest_collection_modifyitems(config, items):
    if not config.getoption("--snax-sim"):
        skip_snax = pytest.mark.skip(reason="needs --snax-sim flag")
        for item in items:
            if "snax" in item.keywords:
                item.add_marker(skip_snax)
