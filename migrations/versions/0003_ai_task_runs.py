"""ai_task_runs: audit/cost log of copilot and admin AI tasks

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-19
"""
from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ai_task_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("username", sa.String(100), nullable=False),
        sa.Column("task", sa.String(50), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=True),
        sa.Column("model", sa.String(100), nullable=True),
        sa.Column("ok", sa.Boolean(), nullable=False),
        sa.Column("error_code", sa.String(50), nullable=True),
        sa.Column("model_calls", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ai_task_runs_username", "ai_task_runs", ["username"])
    op.create_index("ix_ai_task_runs_task", "ai_task_runs", ["task"])
    op.create_index("ix_ai_task_runs_created_at", "ai_task_runs", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_ai_task_runs_created_at", table_name="ai_task_runs")
    op.drop_index("ix_ai_task_runs_task", table_name="ai_task_runs")
    op.drop_index("ix_ai_task_runs_username", table_name="ai_task_runs")
    op.drop_table("ai_task_runs")
