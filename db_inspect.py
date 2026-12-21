"""Read-only database inspection. Run from the project root. Never prints DATABASE_URL."""
import os
import sys

sys.dont_write_bytecode = True          # leave no __pycache__ in the project
sys.path.insert(0, os.getcwd())         # so the project's own app package is importable

SCHEMAS = "('sales', 'shared')"
RELATIONS = f"""
SELECT c.oid AS oid, format('%I.%I', n.nspname, c.relname) AS name,
       CASE c.relkind WHEN 'r' THEN 'table' WHEN 'p' THEN 'partitioned table'
            WHEN 'v' THEN 'view' WHEN 'm' THEN 'materialized view' ELSE 'foreign table' END AS kind,
       has_schema_privilege(n.oid, 'USAGE') AND has_table_privilege(c.oid, 'SELECT') AS can_select,
       c.relrowsecurity AS rls
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname IN {SCHEMAS} AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
ORDER BY n.nspname, c.relname
"""
COLUMNS = """
SELECT attname AS name, format_type(atttypid, atttypmod) AS type, attnotnull AS not_null
FROM pg_attribute WHERE attrelid = :oid AND attnum > 0 AND NOT attisdropped ORDER BY attnum
"""
KEYS = """
SELECT contype AS type, pg_get_constraintdef(oid) AS definition
FROM pg_constraint WHERE conrelid = :oid AND contype IN ('p', 'f') ORDER BY contype DESC, conname
"""


def explain(error):
    """Name the failure without echoing the message, which can contain connection details."""
    message = str(error).lower()
    known = {
        "password authentication failed": "wrong user or password",
        "could not translate host name": "host name cannot be resolved",
        "timeout": "connection timed out",
        "connection refused": "connection refused",
        "could not parse": "DATABASE_URL is malformed (special characters must be URL-encoded)",
        "database_url environment variable is not set": "DATABASE_URL is not set",
        "no module named": "a project dependency is not installed in this Python environment",
        "permission denied": "permission denied",
        "tenant or user not found": "pooler does not recognise the project or user",
    }
    reasons = [text_ for key, text_ in known.items() if key in message]
    return f"{type(error).__name__}: {'; '.join(reasons) or 'unrecognised error (message withheld)'}"


def main():
    from sqlalchemy import text
    from app.data.db import get_db_engine

    with get_db_engine().connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        read_only = conn.execute(text("SELECT current_setting('transaction_read_only')")).scalar()
        if read_only != "on":
            sys.exit("Stopped: could not make the transaction read-only.")

        print("CONNECTION: successful (transaction is read-only)")
        for label, sql in [
            ("Database", "SELECT current_database()"),
            ("Server version", "SELECT current_setting('server_version')"),
            ("User / role", "SELECT current_user"),
            ("Timezone", "SELECT current_setting('TimeZone')"),
        ]:
            print(f"{label}: {conn.execute(text(sql)).scalar()}")

        print("\nSCHEMAS")
        for schema in ("sales", "shared"):
            usage = conn.execute(text(
                "SELECT has_schema_privilege(oid, 'USAGE') FROM pg_namespace WHERE nspname = :s"
            ), {"s": schema}).scalar()
            print(f"  {schema}: " + {None: "DOES NOT EXIST", True: "usable", False: "NO USAGE PERMISSION"}[usage])

        for rel in conn.execute(text(RELATIONS)).mappings().all():
            print(f"\n{rel['name']}  [{rel['kind']}]")
            for col in conn.execute(text(COLUMNS), {"oid": rel["oid"]}).mappings().all():
                print(f"    {col['name']}: {col['type']}, {'NOT NULL' if col['not_null'] else 'nullable'}")
            keys = conn.execute(text(KEYS), {"oid": rel["oid"]}).mappings().all()
            for key in keys:
                print(f"    {key['definition']}")
            if not any(key["type"] == "p" for key in keys) and rel["kind"].endswith("table"):
                print("    (no primary key)")

            if not rel["can_select"]:
                print("    READ: NO SELECT PERMISSION")
                continue
            # Returns only true/false, never row contents. A savepoint keeps one failure from ending the run.
            try:
                with conn.begin_nested():
                    has_rows = conn.execute(text(f"SELECT EXISTS (SELECT 1 FROM {rel['name']})")).scalar()
                note = "" if has_rows else " (no visible rows" + (", row level security is on)" if rel["rls"] else ")")
                print(f"    READ: ok{note}")
            except Exception as error:
                print(f"    READ: failed, {explain(error)}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:
        print("CONNECTION or inspection FAILED:", explain(error))
        sys.exit(1)