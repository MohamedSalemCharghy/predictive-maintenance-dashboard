from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import pbkdf2_hmac
from hmac import compare_digest
from pathlib import Path
from secrets import token_bytes
from zoneinfo import ZoneInfo
import base64
import json
import logging
import os
import re

import pandas as pd
import streamlit as st
from sqlalchemy import Boolean, Column, DateTime, Integer, MetaData, String, Table, Text, create_engine, event, insert, select, text
from sqlalchemy.engine import Engine


CORE_METADATA = MetaData()

app_users = Table(
    "app_users",
    CORE_METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(128), nullable=False, unique=True),
    Column("full_name", String(256), nullable=False),
    Column("password_hash", String(512), nullable=False),
    Column("role", String(64), nullable=False),
    Column("is_active", Boolean, nullable=False, default=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

audit_events = Table(
    "audit_events",
    CORE_METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("app_slug", String(128), nullable=False),
    Column("username", String(128), nullable=False),
    Column("action", String(256), nullable=False),
    Column("entity_type", String(128), nullable=True),
    Column("entity_id", String(128), nullable=True),
    Column("details", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


def env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppSettings:
    app_slug: str
    app_name: str
    base_dir: Path
    environment: str
    database_url: str
    require_login: bool
    seed_demo_data: bool
    timezone: str
    upload_limit_mb: int
    admin_username: str
    admin_password: str | None
    admin_full_name: str
    admin_role: str
    log_level: str
    log_format: str
    log_file: str | None
    trusted_auth_header: str | None
    trusted_auth_name_header: str | None
    trusted_auth_role_header: str | None
    trusted_auth_default_role: str
    allow_sqlite_in_production: bool


@dataclass(frozen=True)
class AuthUser:
    username: str
    full_name: str
    role: str


def read_secret(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    file_path = os.getenv(f"{name}_FILE")
    if value and file_path:
        raise RuntimeError(f"Set either {name} or {name}_FILE, not both.")
    if file_path:
        try:
            return Path(file_path).expanduser().read_text(encoding="utf-8").strip()
        except FileNotFoundError as exc:  # pragma: no cover
            raise RuntimeError(f"Secret file for {name} was not found: {file_path}") from exc
    return value if value is not None else default


def load_settings(app_slug: str, app_name: str, base_dir: Path, default_db_name: str) -> AppSettings:
    prefix = app_slug.upper().replace("-", "_")
    database_url = (
        read_secret(f"{prefix}_DATABASE_URL")
        or read_secret("DATABASE_URL")
        or f"sqlite:///{(base_dir / default_db_name).resolve()}"
    )
    return AppSettings(
        app_slug=app_slug,
        app_name=app_name,
        base_dir=base_dir,
        environment=read_secret("APP_ENV", "development") or "development",
        database_url=database_url,
        require_login=env_flag("APP_REQUIRE_LOGIN", False),
        seed_demo_data=env_flag("APP_SEED_DEMO_DATA", True),
        timezone=read_secret("APP_TIMEZONE", "Europe/Berlin") or "Europe/Berlin",
        upload_limit_mb=int(read_secret("APP_UPLOAD_LIMIT_MB", "15") or "15"),
        admin_username=read_secret("APP_ADMIN_USERNAME", "admin") or "admin",
        admin_password=read_secret("APP_ADMIN_PASSWORD"),
        admin_full_name=read_secret("APP_ADMIN_FULL_NAME", "Production Administrator") or "Production Administrator",
        admin_role=read_secret("APP_ADMIN_ROLE", "admin") or "admin",
        log_level=read_secret("APP_LOG_LEVEL", "INFO") or "INFO",
        log_format=(read_secret("APP_LOG_FORMAT", "text") or "text").lower(),
        log_file=read_secret("APP_LOG_FILE"),
        trusted_auth_header=read_secret("APP_TRUSTED_AUTH_HEADER"),
        trusted_auth_name_header=read_secret("APP_TRUSTED_AUTH_NAME_HEADER"),
        trusted_auth_role_header=read_secret("APP_TRUSTED_AUTH_ROLE_HEADER"),
        trusted_auth_default_role=read_secret("APP_TRUSTED_AUTH_DEFAULT_ROLE", "viewer") or "viewer",
        allow_sqlite_in_production=env_flag("APP_ALLOW_SQLITE_IN_PRODUCTION", False),
    )


def now_iso(settings: AppSettings) -> str:
    return datetime.now(ZoneInfo(settings.timezone)).isoformat(timespec="seconds")


def create_app_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    engine = create_engine(database_url, future=True, pool_pre_ping=True, connect_args=connect_args)
    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:  # type: ignore[no-redef]
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()
    return engine


def ensure_core_tables(engine: Engine) -> None:
    CORE_METADATA.create_all(engine)


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(settings: AppSettings) -> None:
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    formatter: logging.Formatter
    if settings.log_format == "json":
        formatter = JsonLogFormatter()
    else:
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings.log_file:
        log_path = Path(settings.log_file).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))

    for handler in handlers:
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)


def validate_runtime_settings(settings: AppSettings) -> None:
    if settings.environment.lower() != "production":
        return
    if settings.seed_demo_data:
        raise RuntimeError("APP_SEED_DEMO_DATA must be false in production.")
    if settings.database_url.startswith("sqlite") and not settings.allow_sqlite_in_production:
        raise RuntimeError("Production requires PostgreSQL/MySQL unless APP_ALLOW_SQLITE_IN_PRODUCTION=true is set explicitly.")
    if not settings.require_login and not settings.trusted_auth_header:
        raise RuntimeError("Production requires APP_REQUIRE_LOGIN=true or trusted proxy authentication headers.")
    if settings.admin_password == "ChangeMe123!":
        raise RuntimeError("Replace the default admin bootstrap password before starting in production.")



def apply_named_migration(engine: Engine, version: str, description: str, apply_fn) -> bool:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(64) PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TIMESTAMP NOT NULL
                )
                """
            )
        )
        already_applied = conn.execute(
            text("SELECT 1 FROM schema_migrations WHERE version = :version"),
            {"version": version},
        ).scalar_one_or_none()
    if already_applied:
        return False
    apply_fn(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO schema_migrations (version, description, applied_at)
                VALUES (:version, :description, :applied_at)
                """
            ),
            {
                "version": version,
                "description": description,
                "applied_at": datetime.now().astimezone(),
            },
        )
    return True


def load_schema_migrations(engine: Engine) -> pd.DataFrame:
    try:
        with engine.begin() as conn:
            return pd.read_sql_query(
                text("SELECT version, description, applied_at FROM schema_migrations ORDER BY applied_at"),
                conn,
                parse_dates=["applied_at"],
            )
    except Exception:
        return pd.DataFrame(columns=["version", "description", "applied_at"])


PBKDF2_ROUNDS = 260_000


def hash_password(password: str) -> str:
    salt = token_bytes(16)
    digest = pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        _scheme, rounds_text, salt_b64, digest_b64 = stored_hash.split("$", 3)
        rounds = int(rounds_text)
        salt = base64.b64decode(salt_b64.encode())
        expected = base64.b64decode(digest_b64.encode())
    except (TypeError, ValueError):
        return False
    digest = pbkdf2_hmac("sha256", password.encode("utf-8"), salt, rounds)
    return compare_digest(digest, expected)


def seed_admin_user(engine: Engine, settings: AppSettings) -> None:
    if not settings.admin_password:
        return
    with engine.begin() as conn:
        existing = conn.execute(select(app_users.c.id).where(app_users.c.username == settings.admin_username)).scalar_one_or_none()
        if existing is not None:
            return
        now = datetime.now().astimezone()
        conn.execute(
            insert(app_users).values(
                username=settings.admin_username,
                full_name=settings.admin_full_name,
                password_hash=hash_password(settings.admin_password),
                role=settings.admin_role,
                is_active=True,
                created_at=now,
                updated_at=now,
            )
        )


def get_request_headers() -> dict[str, str]:
    context = getattr(st, "context", None)
    headers = getattr(context, "headers", None)
    if headers is None:
        return {}
    try:
        items = list(headers.items())
    except Exception:
        try:
            items = [(key, headers[key]) for key in headers.keys()]
        except Exception:
            return {}

    normalized: dict[str, str] = {}
    for key, value in items:
        if isinstance(value, (list, tuple)):
            normalized[str(key).lower()] = ", ".join(str(item) for item in value)
        else:
            normalized[str(key).lower()] = str(value)
    return normalized


def parse_role_claim(value: str | None, default_role: str) -> str:
    if not value:
        return default_role
    for token in re.split(r"[\s,;|]+", value.strip()):
        normalized = token.strip().lower()
        if normalized in {"viewer", "operator", "engineer", "manager", "admin"}:
            return normalized
    return default_role


def resolve_trusted_auth_user(settings: AppSettings) -> AuthUser | None:
    if not settings.trusted_auth_header:
        return None
    headers = get_request_headers()
    username = headers.get(settings.trusted_auth_header.lower(), "").strip()
    if not username:
        return None
    full_name_header = settings.trusted_auth_name_header or settings.trusted_auth_header
    role_header = headers.get((settings.trusted_auth_role_header or "").lower())
    return AuthUser(
        username=username,
        full_name=headers.get(full_name_header.lower(), username).strip(),
        role=parse_role_claim(role_header, settings.trusted_auth_default_role),
    )


def ensure_authorized_session(engine: Engine, settings: AppSettings, allowed_roles: set[str] | None = None) -> AuthUser:
    if not settings.require_login:
        with st.sidebar:
            st.caption("Login disabled for local development.")
        return AuthUser(username="local-dev", full_name="Local Development Session", role="admin")

    session_key = f"{settings.app_slug}_auth_user"
    trusted_user = resolve_trusted_auth_user(settings)
    if trusted_user:
        st.session_state[session_key] = asdict(trusted_user)

    stored_user = st.session_state.get(session_key)
    with st.sidebar:
        st.subheader("Access")
        if stored_user:
            current = AuthUser(**stored_user)
            st.success(f"{current.full_name} ({current.role})")
            if trusted_user:
                st.caption("Authenticated by trusted proxy headers.")
            elif st.button("Log out", use_container_width=True, key=f"{settings.app_slug}_logout"):
                st.session_state.pop(session_key, None)
                st.rerun()
        else:
            with st.form(f"{settings.app_slug}_login", clear_on_submit=True):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Log in", use_container_width=True)
                if submitted:
                    with engine.begin() as conn:
                        record = conn.execute(
                            select(app_users).where(app_users.c.username == username.strip(), app_users.c.is_active.is_(True))
                        ).mappings().first()
                    if record and verify_password(password, record["password_hash"]):
                        st.session_state[session_key] = {
                            "username": record["username"],
                            "full_name": record["full_name"],
                            "role": record["role"],
                        }
                        st.rerun()
                    st.error("Invalid username or password.")

            with engine.begin() as conn:
                first_user = conn.execute(select(app_users.c.id)).first()
            if first_user is None and not settings.admin_password:
                st.error("No users exist yet. Set APP_ADMIN_PASSWORD to bootstrap the first admin account.")
            st.stop()

    current = AuthUser(**st.session_state[session_key])
    if allowed_roles and current.role not in allowed_roles:
        st.error(f"Role '{current.role}' is not allowed to access this application.")
        st.stop()
    return current


def record_audit_event(
    engine: Engine,
    settings: AppSettings,
    username: str,
    action: str,
    entity_type: str = "",
    entity_id: str = "",
    details: dict | None = None,
) -> None:
    with engine.begin() as conn:
        conn.execute(
            insert(audit_events).values(
                app_slug=settings.app_slug,
                username=username,
                action=action,
                entity_type=entity_type or None,
                entity_id=entity_id or None,
                details=json.dumps(details or {}, ensure_ascii=True),
                created_at=datetime.now().astimezone(),
            )
        )


def load_audit_events(engine: Engine, settings: AppSettings, limit: int = 50) -> pd.DataFrame:
    query = """
        SELECT username, action, entity_type, entity_id, details, created_at
        FROM audit_events
        WHERE app_slug = :app_slug
        ORDER BY created_at DESC
        LIMIT :limit
    """
    with engine.begin() as conn:
        return pd.read_sql_query(query, conn, params={"app_slug": settings.app_slug, "limit": limit}, parse_dates=["created_at"])


def render_shell(settings: AppSettings, accent: str, title: str, description: str, eyebrow: str = "Industrial Production App") -> None:
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(
        f"""
        <style>
            .stApp {{
                background: linear-gradient(180deg, #f8fbfe 0%, #eef5fb 56%, #e7eff8 100%);
                color: #17324a;
            }}
            [data-testid="stHeader"] {{
                background: rgba(255, 255, 255, 0.9);
                border-bottom: 1px solid #d8e5f2;
            }}
            .block-container {{
                max-width: 1420px;
                padding-top: 1.4rem;
            }}
            .hero {{
                background: linear-gradient(120deg, rgba(255, 255, 255, 0.96), rgba(47, 136, 214, 0.08));
                border: 1px solid #d6e3ef;
                border-radius: 22px;
                box-shadow: 0 14px 34px rgba(23, 50, 74, 0.07);
                padding: 1.45rem 1.6rem;
                margin-bottom: 1rem;
            }}
            .hero-top {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 1rem;
                flex-wrap: wrap;
            }}
            .eyebrow {{
                color: {accent};
                text-transform: uppercase;
                letter-spacing: 0.13rem;
                font-size: 0.78rem;
                font-weight: 800;
            }}
            .env-pill {{
                border: 1px solid #cfe0ef;
                border-radius: 999px;
                padding: 0.28rem 0.7rem;
                color: #46627b;
                background: rgba(255, 255, 255, 0.85);
                font-size: 0.78rem;
                font-weight: 700;
            }}
            .hero h1 {{
                margin: 0.5rem 0 0;
                font-size: 2rem;
                line-height: 1.1;
            }}
            .hero p {{
                margin: 0.55rem 0 0;
                color: #52697c;
                max-width: 72rem;
            }}
            div[data-testid="stMetric"] {{
                background: rgba(255, 255, 255, 0.92);
                border: 1px solid #d6e3ef;
                border-radius: 18px;
                padding: 0.42rem;
                box-shadow: 0 12px 24px rgba(23, 50, 74, 0.05);
            }}
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.45rem;
            }}
            .stTabs [data-baseweb="tab"] {{
                background: rgba(255, 255, 255, 0.78);
                border: 1px solid #d9e5f0;
                border-radius: 999px;
                padding: 0.35rem 0.85rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-top">
                <div class="eyebrow">{eyebrow}</div>
                <div class="env-pill">{settings.environment.upper()} · {settings.timezone}</div>
            </div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
