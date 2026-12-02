"""
Helper: build users.csv with hashed passwords.

Run this once (or whenever you want to add a user):
    python make_users.py

It writes users.csv with two columns: username, password_hash.
Plain-text passwords are never stored - only the hash.
"""

import csv
import hashlib

# --- demo accounts (username -> plain password) -------------------------
# These are dummy accounts for the prototype only.
DEMO_USERS = {
    "nurse1": "carepass1",
    "admin1": "adminpass1",
    "grace":  "gracepass1",
}


def hash_password(plain: str) -> str:
    """Return the SHA-256 hash of a password. The plain text is discarded."""
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def main() -> None:
    with open("users.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["username", "password_hash"])
        for username, plain in DEMO_USERS.items():
            writer.writerow([username, hash_password(plain)])
    print(f"Wrote users.csv with {len(DEMO_USERS)} accounts.")
    for u in DEMO_USERS:
        print(f"  - {u}")


if __name__ == "__main__":
    main()
