import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .db_models import Base

# SQLite for local dev — zero setup needed. Override DATABASE_URL in the
# environment (e.g. "postgresql://user:pass@host/dbname") for production
# without touching any model or logic code.
DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./klassed.db")

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Call this once on startup to create all tables."""
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
