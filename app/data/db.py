
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine


# Load the root project .env
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")


def normalize_db_url(url: str) -> str:
    """Ensure SQLAlchemy uses Psycopg 3."""
    if url.startswith("postgres://"):
        return url.replace(
            "postgres://",
            "postgresql+psycopg://",
            1
        )

    if url.startswith("postgresql://"):
        return url.replace(
            "postgresql://",
            "postgresql+psycopg://",
            1
        )

    return url


@lru_cache(maxsize=1)
def get_db_engine() -> Engine:
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL is missing from root .env")

    return create_engine(
        normalize_db_url(DATABASE_URL),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        connect_args={
            "sslmode": "require"
        }
    )
