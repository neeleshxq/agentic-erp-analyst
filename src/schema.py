from .database import connect, list_tables


def get_schema_text(include_internal: bool = False):
    with connect(read_only=True) as con:
        tables = list_tables(con, include_internal=include_internal)
        if not tables:
            return "No tables are loaded."

        parts = []
        for table in tables:
            columns = con.execute(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_name = ? AND table_schema = 'main'
                ORDER BY ordinal_position
                """,
                [table],
            ).fetchall()
            lines = [f"TABLE {table}:"]
            lines += [f"  - {name}: {dtype}" for name, dtype in columns]
            parts.append("\n".join(lines))
        return "\n\n".join(parts)
