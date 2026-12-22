from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from agent_research.config import Settings

SCHEMA_REVISION = "0007_evaluation_results"


def create_database_engine(settings: Settings) -> Engine:
    if settings.database_url is None:
        raise ValueError("A PostgreSQL URL is required to connect")
    url = make_url(settings.database_url.get_secret_value()).set(drivername="postgresql+psycopg")
    timeout = settings.database_timeout_seconds
    options = " ".join(url.normalized_query.get("options", ()))
    return create_engine(
        url,
        connect_args={"connect_timeout": timeout, "options": f"{options} -c statement_timeout={timeout * 1000}".strip()},
        pool_timeout=timeout,
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_pre_ping=True,
        hide_parameters=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker:
    return sessionmaker(bind=engine)


def schema_is_ready(engine: Engine) -> bool:
    try:
        with engine.connect() as connection:
            versions = connection.execute(text("SELECT version_num FROM alembic_version")).scalars().all()
    except SQLAlchemyError:
        return False
    return versions == [SCHEMA_REVISION]
