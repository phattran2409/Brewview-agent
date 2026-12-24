from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect


def test_migrations_upgrade_and_downgrade_on_disposable_db(tmp_path):
    db = (tmp_path / "migrate.db").as_posix()
    config = Config("alembic.ini")
    config.attributes["url"] = f"sqlite+aiosqlite:///{db}"

    command.upgrade(config, "head")
    tables = set(inspect(create_engine(f"sqlite:///{db}")).get_table_names())
    assert {"conversations", "messages", "tool_calls", "ai_task_runs", "cafe_documents"} <= tables

    command.downgrade(config, "base")
    assert not {"conversations", "messages", "tool_calls", "ai_task_runs", "cafe_documents"} & set(inspect(create_engine(f"sqlite:///{db}")).get_table_names())
