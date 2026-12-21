"""Shared fixtures. `pyproject.toml` sets pythonpath = ["src", "."]."""
import pytest


@pytest.fixture(autouse=True)
def _isolated_server_locks(tmp_path, monkeypatch):
    """Every test gets its own lock namespace (baselines.common.run_provenance.lock_server)."""
    monkeypatch.setenv("FLUID_SERVER_LOCK_DIR", str(tmp_path / "locks"))


@pytest.fixture
def synthetic_bench(tmp_path, monkeypatch):
    """A small fictional benchmark in the FLUID-Bench layout, with its own results root."""
    from fluid.data import loader
    from fluid.data.synthetic import write_synthetic_bench
    bench = write_synthetic_bench(tmp_path / "bench")
    monkeypatch.setenv("FLUID_BENCH_ROOT", str(bench))
    monkeypatch.setenv("FLUID_RESULTS_ROOT", str(tmp_path / "results"))
    for fn in (getattr(loader, name) for name in dir(loader)):
        if hasattr(fn, "cache_clear"):
            fn.cache_clear()
    return bench
