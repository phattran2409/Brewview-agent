"""pgvector column type without the `pgvector` package (no new dependency).

Values travel as pgvector's text form "[0.1,0.2,...]". On PostgreSQL the column is vector(768) and search runs in
SQL (`<=>`, HNSW index). SQLite (tests) stores the same text and search falls back to Python.
"""

from sqlalchemy.types import UserDefinedType

VECTOR_DIMENSIONS = 768  # changing it needs a new migration and a full re-embed


class Vector(UserDefinedType):
    cache_ok = True

    def __init__(self, dimensions: int = VECTOR_DIMENSIONS):
        self.dimensions = dimensions

    def get_col_spec(self, **_) -> str:
        return f"vector({self.dimensions})"

    def bind_processor(self, dialect):
        def process(value):
            return None if value is None else to_text(value)
        return process

    def result_processor(self, dialect, coltype):
        def process(value):
            return None if value is None else from_text(value)
        return process


def to_text(values) -> str:
    return "[" + ",".join(f"{float(v):.7g}" for v in values) + "]"


def from_text(value) -> list[float]:
    if isinstance(value, str):
        inner = value.strip().strip("[]")
        return [float(x) for x in inner.split(",")] if inner else []
    return [float(x) for x in value]
