"""Local user authentication with salted PBKDF2-HMAC-SHA256 hashing."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Tuple

from trueform.services.database import Database, UserAccount


class AuthError(ValueError):
    """Raised when registration or login validation fails."""


def hash_password(password: str, salt: str | None = None) -> Tuple[str, str]:
    """Return (hex_hash, hex_salt) using PBKDF2-HMAC-SHA256."""
    actual_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt.encode("utf-8"),
        120_000,
    ).hex()
    return digest, actual_salt


class AuthService:
    """Handles user registration, sign-in, and quick demo profile access."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def register(
        self,
        username: str,
        display_name: str,
        password: str,
        fitness_goal: str = "General Strength & Form",
    ) -> UserAccount:
        """Register a new local user account."""
        clean_user = username.strip().lower()
        if len(clean_user) < 3:
            raise AuthError("Username must be at least 3 characters.")
        if len(password) < 4:
            raise AuthError("Password must be at least 4 characters.")
        if self.db.get_user_auth_row(clean_user) is not None:
            raise AuthError("Username already exists. Choose another or sign in.")

        pw_hash, salt = hash_password(password)
        return self.db.create_user(
            username=clean_user,
            display_name=display_name.strip() or clean_user,
            password_hash=pw_hash,
            salt=salt,
            fitness_goal=fitness_goal,
        )

    def login(self, username: str, password: str) -> UserAccount:
        """Verify credentials and return the UserAccount."""
        row = self.db.get_user_auth_row(username)
        if row is None:
            raise AuthError("No account found for that username.")
        computed, _ = hash_password(password, row["salt"])
        if not hmac.compare_digest(computed, row["password_hash"]):
            raise AuthError("Incorrect password.")
        return UserAccount(
            user_id=int(row["id"]),
            username=row["username"],
            display_name=row["display_name"],
            fitness_goal=row["fitness_goal"],
            created_at=row["created_at"],
        )

    def ensure_demo_user(self) -> UserAccount:
        """Return or create the built-in local Athlete Demo profile."""
        existing = self.db.get_user_auth_row("athlete")
        if existing is not None:
            return UserAccount(
                user_id=int(existing["id"]),
                username=existing["username"],
                display_name=existing["display_name"],
                fitness_goal=existing["fitness_goal"],
                created_at=existing["created_at"],
            )
        pw_hash, salt = hash_password("trueform")
        return self.db.create_user(
            username="athlete",
            display_name="Demo Athlete",
            password_hash=pw_hash,
            salt=salt,
            fitness_goal="Build Clean Technique",
        )
