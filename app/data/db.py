import os
from functools import lru_cache
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

load_dotenv()


def normalize_db_url(db_url: str) -> str:
    if db_url.startswith("postgres://"):
        return db_url.replace("postgres://", "postgresql+psycopg2://", 1)
    if db_url.startswith("postgresql://"):
        return db_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return db_url


@lru_cache(maxsize=1)
def get_db_engine() -> Engine:
    """Return a cached SQLAlchemy engine connected to the central PostgreSQL database."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise ValueError("DATABASE_URL environment variable is not set in .env")
    return create_engine(
        normalize_db_url(db_url),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
    )