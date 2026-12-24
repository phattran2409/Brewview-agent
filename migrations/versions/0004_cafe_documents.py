"""cafe_documents: pgvector store for semantic search (768-dim gemini-embedding-001)

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-19
"""
from alembic import op
import sqlalchemy as sa

from app.db.types import VECTOR_DIMENSIONS, Vector

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    postgres = op.get_bind().dialect.name == "postgresql"
    if postgres:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "cafe_documents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("cafe_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("model", sa.String(100), nullable=False),
        sa.Column("embedding", Vector(VECTOR_DIMENSIONS) if postgres else sa.Text(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("cafe_id", "kind", name="uq_cafe_documents_cafe_kind"),
    )
    op.create_index("ix_cafe_documents_cafe_id", "cafe_documents", ["cafe_id"])
    if postgres:
        # Cosine distance (<=>) on normalized vectors; HNSW keeps search fast as the index grows.
        op.execute("CREATE INDEX ix_cafe_documents_embedding ON cafe_documents USING hnsw (embedding vector_cosine_ops)")


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS ix_cafe_documents_embedding")
    op.drop_index("ix_cafe_documents_cafe_id", table_name="cafe_documents")
    op.drop_table("cafe_documents")
    # The vector extension is left installed: other objects may use it.
