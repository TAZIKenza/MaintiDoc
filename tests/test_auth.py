import sqlite3

import pytest

from maintidoc import auth


@pytest.fixture
def temporary_auth_db(tmp_path, monkeypatch):
    monkeypatch.setattr(
        auth,
        "AUTH_DB_PATH",
        tmp_path / "test_auth.sqlite3",
    )


def test_no_user_initially(temporary_auth_db):
    assert auth.has_user() is False


def test_create_first_user(temporary_auth_db):
    assert auth.create_user("admin", "MotDePasseTest2026!") is True
    assert auth.has_user() is True


def test_second_user_is_rejected(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    with pytest.raises(ValueError, match="existe déjà"):
        auth.create_user("second", "AutreMotDePasse2026!")


def test_authentication_accepts_correct_password(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    assert auth.authenticate_user(
        "admin",
        "MotDePasseTest2026!",
    ) is True


def test_authentication_rejects_wrong_password(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    assert auth.authenticate_user(
        "admin",
        "MauvaisMotDePasse2026!",
    ) is False


def test_authentication_rejects_unknown_username(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    assert auth.authenticate_user(
        "unknown",
        "MotDePasseTest2026!",
    ) is False


def test_password_is_not_stored_in_plain_text(temporary_auth_db):
    password = "MotDePasseTest2026!"
    auth.create_user("admin", password)

    with sqlite3.connect(auth.AUTH_DB_PATH) as db:
        row = db.execute(
            "SELECT password_hash FROM users WHERE id = 1"
        ).fetchone()

    assert row is not None
    assert row[0] != password
    assert row[0].startswith("$argon2id$")


def test_short_password_is_rejected(temporary_auth_db):
    with pytest.raises(ValueError, match="12 caractères"):
        auth.create_user("admin", "tropcourt")


def test_invalid_username_is_rejected(temporary_auth_db):
    with pytest.raises(ValueError, match="identifiant"):
        auth.create_user("admin utilisateur", "MotDePasseTest2026!")


def test_first_user_is_created_as_admin(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    user = auth.authenticate_user_with_role(
        "admin",
        "MotDePasseTest2026!",
    )

    assert user is not None
    assert user["username"] == "admin"
    assert user["role"] == "admin"


def test_admin_can_create_technician(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    result = auth.create_user_by_admin(
        actor_username="admin",
        username="technicien",
        password="MotDePasseTech2026!",
        role="technician",
    )

    assert result is True

    user = auth.authenticate_user_with_role(
        "technicien",
        "MotDePasseTech2026!",
    )

    assert user is not None
    assert user["role"] == "technician"


def test_admin_can_create_viewer(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    auth.create_user_by_admin(
        actor_username="admin",
        username="lecteur",
        password="MotDePasseLect2026!",
        role="viewer",
    )

    user = auth.authenticate_user_with_role(
        "lecteur",
        "MotDePasseLect2026!",
    )

    assert user is not None
    assert user["role"] == "viewer"


@pytest.mark.parametrize("role", ["technician", "viewer"])
def test_non_admin_cannot_create_accounts(
    temporary_auth_db,
    role,
):
    auth.create_user("admin", "MotDePasseTest2026!")

    auth.create_user_by_admin(
        actor_username="admin",
        username="utilisateur",
        password="MotDePasseUser2026!",
        role=role,
    )

    with pytest.raises(PermissionError, match="administrateur"):
        auth.create_user_by_admin(
            actor_username="utilisateur",
            username="nouveau",
            password="MotDePasseNew2026!",
            role="admin",
        )

    assert auth.authenticate_user_with_role(
        "nouveau",
        "MotDePasseNew2026!",
    ) is None


def test_unknown_user_cannot_create_accounts(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    with pytest.raises(PermissionError, match="administrateur"):
        auth.create_user_by_admin(
            actor_username="inconnu",
            username="nouveau",
            password="MotDePasseNew2026!",
            role="technician",
        )


def test_admin_can_assign_admin_role(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    auth.create_user_by_admin(
        actor_username="admin",
        username="second_admin",
        password="MotDePasseAdmin2026!",
        role="admin",
    )

    user = auth.authenticate_user_with_role(
        "second_admin",
        "MotDePasseAdmin2026!",
    )

    assert user is not None
    assert user["role"] == "admin"


def test_invalid_role_is_rejected(temporary_auth_db):
    auth.create_user("admin", "MotDePasseTest2026!")

    with pytest.raises(ValueError, match="Rôle invalide"):
        auth.create_user_by_admin(
            actor_username="admin",
            username="nouveau",
            password="MotDePasseNew2026!",
            role="superuser",
        )


def test_authenticate_user_remains_backward_compatible(
    temporary_auth_db,
):
    auth.create_user("admin", "MotDePasseTest2026!")

    assert auth.authenticate_user(
        "admin",
        "MotDePasseTest2026!",
    ) is True
