"""
Authentication for CareMessage AI System (prototype).

Checks a username/password against users.csv. Passwords are stored as
SHA-256 hashes, never in plain text - the entered password is hashed and
the hashes are compared.

NOTE: this is a teaching prototype. A production system would use a
proper user store, salted hashes (e.g. bcrypt), rate limiting, and HTTPS.
"""

import csv
import hashlib
from pathlib import Path

# users.csv sits next to this file
USERS_FILE = Path(__file__).parent / "users.csv"


def hash_password(plain: str) -> str:
    """Hash a password the same way make_users.py does."""
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def load_users() -> dict[str, str]:
    """
    Read users.csv into {username: password_hash}.

    Returns an empty dict if the file is missing, so the app still runs
    (login will simply always fail) instead of crashing.
    """
    if not USERS_FILE.exists():
        return {}

    users: dict[str, str] = {}
    with open(USERS_FILE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            users[row["username"].strip()] = row["password_hash"].strip()
    return users


def check_credentials(username: str, password: str) -> bool:
    """True if the username exists and the password matches its hash."""
    users = load_users()
    stored_hash = users.get(username.strip())
    if stored_hash is None:
        return False
    return hash_password(password) == stored_hash
