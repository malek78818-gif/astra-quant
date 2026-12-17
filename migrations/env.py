"""Alembic environment: database URL from ASTRA_DATABASE_URL or the settings file."""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import text

from astra.db.models import SCHEMAS, Base
from astra.db.session import make_engine

config = context.config


def _url() -> str:
    if url := os.environ.get("ASTRA_DATABASE_URL"):
        return url
    from astra.config.settings import load_settings

    return load_settings().database_url


def run_migrations_online() -> None:
    engine = make_engine(_url())
    with engine.connect() as conn:
        for s in SCHEMAS:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{s}"'))
        conn.commit()
        context.configure(connection=conn, target_metadata=Base.metadata, include_schemas=True,
                          version_table_schema="ops", compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=Base.metadata, literal_binds=True, include_schemas=True,
                      version_table_schema="ops")
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
