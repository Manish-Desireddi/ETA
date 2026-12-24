"""
Centralized Configuration Module for CascadeETA System.
Enforces strict zero-fallback environment configuration via root .env.
Authored and engineered by Manish Kumar Desireddi.
"""

import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# Locate and load root .env (or fall back to .env.example)
ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
ENV_EXAMPLE_PATH = ROOT_DIR / ".env.example"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
elif ENV_EXAMPLE_PATH.exists():
    load_dotenv(dotenv_path=ENV_EXAMPLE_PATH)
else:
    load_dotenv()


def _get_required_env(key: str) -> str:
    """Retrieve an environment variable or raise RuntimeError with zero fallback."""
    val = os.environ.get(key)
    if val is None or val.strip() == "":
        raise RuntimeError(f"Missing required environment variable: '{key}'. Zero-fallback policy enforced.")
    return val.strip()


class Settings:
    def __init__(self) -> None:
        # Networking & Endpoints
        self.backend_host: str = _get_required_env("BACKEND_HOST")
        self.backend_port: int = int(os.environ.get("PORT") or _get_required_env("BACKEND_PORT"))
        self.backend_url: str = _get_required_env("BACKEND_URL")
        self.frontend_primary_port: int = int(_get_required_env("FRONTEND_PRIMARY_PORT"))
        self.frontend_fallback_port: int = int(_get_required_env("FRONTEND_FALLBACK_PORT"))
        self.next_public_app_url: str = _get_required_env("NEXT_PUBLIC_APP_URL")
        self.next_public_backend_url: str = _get_required_env("NEXT_PUBLIC_BACKEND_URL")
        
        # CORS Origins
        raw_cors: str = _get_required_env("CORS_ALLOWED_ORIGINS")
        self.cors_allowed_origins: List[str] = [orig.strip() for orig in raw_cors.split(",") if orig.strip()]
        
        # Access control. No key means the API is open and only rate limited.
        self.api_key: str = os.environ.get("API_KEY", "").strip()
        self.rate_limit_per_minute: int = int(_get_required_env("RATE_LIMIT_PER_MINUTE"))
        self.simulate_limit_per_minute: int = int(_get_required_env("SIMULATE_LIMIT_PER_MINUTE"))
        debug = os.environ.get("DEBUG") == "1"
        self.log_level: str = "DEBUG" if debug else os.environ.get("LOG_LEVEL", "INFO").upper()

        # Paths & Storage
        self.database_path: Path = ROOT_DIR / _get_required_env("DATABASE_PATH")
        self.raw_csv_path: Path = ROOT_DIR / _get_required_env("RAW_CSV_PATH")
        self.raw_data_url: str = _get_required_env("RAW_DATA_URL")
        self.models_dir: Path = ROOT_DIR / _get_required_env("MODELS_DIR")
        self.benchmark_metrics_path: Path = ROOT_DIR / _get_required_env("BENCHMARK_METRICS_PATH")
        
        # Pipeline & Topology Parameters
        self.cascade_target_journeys: int = int(_get_required_env("CASCADE_TARGET_JOURNEYS"))
        self.min_journey_legs: int = int(_get_required_env("MIN_JOURNEY_LEGS"))


settings = Settings()