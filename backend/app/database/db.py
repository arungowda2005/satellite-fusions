"""SQLAlchemy engine and session management (PostgreSQL+PostGIS ready, SQLite local fallback)."""

from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from backend.app.core.config import DATABASE_URL

is_sqlite = DATABASE_URL.startswith("sqlite")
if is_sqlite and ":///" in DATABASE_URL and ":memory:" not in DATABASE_URL:
    _sqlite_path = DATABASE_URL.split(":///", 1)[1]
    if _sqlite_path:
        Path(_sqlite_path).parent.mkdir(parents=True, exist_ok=True)
connect_args = {"check_same_thread": False} if is_sqlite else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    future=True,
    pool_pre_ping=not is_sqlite,
)

if is_sqlite:
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.execute("PRAGMA journal_mode=WAL;")
        cursor.close()

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from backend.app.database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def db_backend_info() -> dict:
    return {
        "dialect": engine.dialect.name,
        "is_sqlite_fallback": is_sqlite,
        "postgis_ready_schema": "backend/app/database/migrations/001_init_postgis.sql",
    }
