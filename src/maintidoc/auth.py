import sqlite3
from datetime import datetime, timezone
from pathlib import Path
import re

from argon2 import PasswordHasher
from argon2.exceptions import (
    VerifyMismatchError,
    VerificationError,
    InvalidHashError,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
AUTH_DB_PATH = ROOT_DIR / "data" / "processed" / "maintidoc_auth.sqlite3"

ROLES = {"admin", "technician", "viewer"}

password_hasher = PasswordHasher()


def _connect():
    AUTH_DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(
        AUTH_DB_PATH,
        timeout=10,
    )
    connection.row_factory = sqlite3.Row
    return connection


def initialize_auth_db():
    with _connect() as db:
        db.execute("BEGIN IMMEDIATE")

        table = db.execute("""
            SELECT sql
            FROM sqlite_master
            WHERE type = 'table' AND name = 'users'
        """).fetchone()

        if table is None:
            db.execute("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('admin', 'technician', 'viewer')),
                    created_at TEXT NOT NULL
                )
            """)
            return

        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(users)").fetchall()
        }

        old_sql = (table["sql"] or "").upper()

        migration_needed = (
            "role" not in columns
            or "CHECK (ID = 1)" in old_sql
        )

        if migration_needed:
            db.execute("""
                ALTER TABLE users
                RENAME TO users_legacy_rbac
            """)

            db.execute("""
                CREATE TABLE users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('admin', 'technician', 'viewer')),
                    created_at TEXT NOT NULL
                )
            """)

            legacy_columns = {
                row["name"]
                for row in db.execute(
                    "PRAGMA table_info(users_legacy_rbac)"
                ).fetchall()
            }

            if "role" in legacy_columns:
                db.execute("""
                    INSERT INTO users (
                        id, username, password_hash, role, created_at
                    )
                    SELECT
                        id,
                        username,
                        password_hash,
                        CASE
                            WHEN role IN ('admin', 'technician', 'viewer')
                            THEN role
                            ELSE 'admin'
                        END,
                        created_at
                    FROM users_legacy_rbac
                """)
            else:
                db.execute("""
                    INSERT INTO users (
                        id, username, password_hash, role, created_at
                    )
                    SELECT
                        id,
                        username,
                        password_hash,
                        'admin',
                        created_at
                    FROM users_legacy_rbac
                """)

            db.execute("DROP TABLE users_legacy_rbac")


def has_user():
    initialize_auth_db()

    with _connect() as db:
        row = db.execute(
            "SELECT 1 FROM users LIMIT 1"
        ).fetchone()

    return row is not None


def _validate_credentials(username: str, password: str):
    if not isinstance(username, str):
        raise ValueError("Identifiant invalide.")

    username = username.strip()

    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,50}", username):
        raise ValueError(
            "L'identifiant doit contenir 3 à 50 caractères "
            "alphanumériques, points, tirets ou underscores."
        )

    if not isinstance(password, str) or len(password) < 12:
        raise ValueError(
            "Le mot de passe doit contenir au moins 12 caractères."
        )

    if len(password) > 1024:
        raise ValueError("Mot de passe trop long.")

    return username


def create_user(username: str, password: str):
    """Crée le premier compte, automatiquement administrateur."""

    username = _validate_credentials(username, password)
    password_hash = password_hasher.hash(password)
    created_at = datetime.now(timezone.utc).isoformat()

    initialize_auth_db()

    try:
        with _connect() as db:
            db.execute("BEGIN IMMEDIATE")

            count = db.execute(
                "SELECT COUNT(*) FROM users"
            ).fetchone()[0]

            if count != 0:
                raise ValueError(
                    "Un compte existe déjà. "
                    "La création des comptes suivants exige un administrateur."
                )

            db.execute(
                """
                INSERT INTO users (
                    username, password_hash, role, created_at
                )
                VALUES (?, ?, 'admin', ?)
                """,
                (username, password_hash, created_at),
            )

    except sqlite3.IntegrityError as error:
        raise ValueError(
            "Ce nom d'utilisateur existe déjà."
        ) from error

    return True


def create_user_by_admin(
    actor_username: str,
    username: str,
    password: str,
    role: str,
):
    """Crée un compte uniquement si l'auteur est réellement administrateur."""

    username = _validate_credentials(username, password)

    if not isinstance(actor_username, str):
        raise ValueError("Administrateur non autorisé.")

    if role not in ROLES:
        raise ValueError("Rôle invalide.")

    password_hash = password_hasher.hash(password)
    created_at = datetime.now(timezone.utc).isoformat()

    initialize_auth_db()

    try:
        with _connect() as db:
            db.execute("BEGIN IMMEDIATE")

            actor = db.execute(
                """
                SELECT role
                FROM users
                WHERE username = ?
                """,
                (actor_username.strip(),),
            ).fetchone()

            if actor is None or actor["role"] != "admin":
                raise PermissionError(
                    "Seul un administrateur peut créer des comptes."
                )

            db.execute(
                """
                INSERT INTO users (
                    username, password_hash, role, created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (username, password_hash, role, created_at),
            )

    except sqlite3.IntegrityError as error:
        raise ValueError(
            "Ce nom d'utilisateur existe déjà."
        ) from error

    return True


def authenticate_user_with_role(username: str, password: str):
    """Authentifie un utilisateur et retourne son rôle."""

    if not isinstance(username, str) or not isinstance(password, str):
        return None

    initialize_auth_db()

    with _connect() as db:
        row = db.execute(
            """
            SELECT id, username, password_hash, role
            FROM users
            WHERE username = ?
            """,
            (username.strip(),),
        ).fetchone()

    if row is None:
        return None

    try:
        password_hasher.verify(row["password_hash"], password)

    except (
        VerifyMismatchError,
        VerificationError,
        InvalidHashError,
    ):
        return None

    if password_hasher.check_needs_rehash(row["password_hash"]):
        new_hash = password_hasher.hash(password)

        with _connect() as db:
            db.execute(
                """
                UPDATE users
                SET password_hash = ?
                WHERE id = ?
                """,
                (new_hash, row["id"]),
            )

    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
    }


def authenticate_user(username: str, password: str) -> bool:
    """Conserve la compatibilité avec les anciens appels."""

    return authenticate_user_with_role(username, password) is not None
