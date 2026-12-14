"""
Pytest bootstrap: run the suite against a throwaway copy of the DuckDB file so tests that
trigger audit writes never mutate the tracked data/eta.duckdb. Must set env before
src.config is imported by any test module.
"""
import os
import shutil
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_src_db = _ROOT / os.environ.get("DATABASE_PATH", "data/eta.duckdb")
_tmp_dir = Path(tempfile.mkdtemp(prefix="cascade_eta_test_"))
_tmp_db = _tmp_dir / "eta.duckdb"
if _src_db.exists():
    shutil.copy2(_src_db, _tmp_db)

os.environ["DATABASE_PATH"] = str(_tmp_db)
os.environ["PERSIST_SIMULATION_LOG"] = "1"


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_tmp_dir, ignore_errors=True)
