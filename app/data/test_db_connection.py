
from sqlalchemy import text

from app.data.db import get_db_engine


def test_database_connection():
    engine = get_db_engine()

    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT version()")
        )

        version = result.scalar()

        assert version is not None

        print("Database connection successful!")
        print("PostgreSQL:", version.split(",")[0])

    engine.dispose()


if __name__ == "__main__":
    test_database_connection()
