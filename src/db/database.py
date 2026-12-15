"""Configuration de la connexion SQLAlchemy (PostgreSQL avec repli local SQLite)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE_PATH = PROJECT_ROOT / "data" / "maintenance.db"


class Base(DeclarativeBase):
    """Classe de base pour tous les modèles relationnels SQLAlchemy."""


def resolve_database_url() -> str:
    """Résout l'URL de base de données depuis `.env` ou bascule sur SQLite local."""
    raw_url = (os.getenv("DATABASE_URL") or "").strip()
    if not raw_url:
        DEFAULT_SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{DEFAULT_SQLITE_PATH.as_posix()}"

    if raw_url.startswith("postgresql://"):
        return raw_url.replace("postgresql://", "postgresql+psycopg://", 1)

    return raw_url


def create_db_engine(database_url: str | None = None) -> Engine:
    """Crée un moteur SQLAlchemy adapté à PostgreSQL ou SQLite."""
    url = database_url or resolve_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


DATABASE_URL = resolve_database_url()
engine = create_db_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(target_engine: Engine | None = None) -> None:
    """Crée les tables dans la base si elles n'existent pas encore."""
    import src.db.models  # noqa: F401 - enregistre les modèles auprès de Base.metadata

    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    """Dépendance FastAPI fournissant une session DB fermée proprement après requête."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
