#!/usr/bin/env python3
"""Import users from the Higgs TTS project database into this project.

Both projects store users in an identical SQLAlchemy table and hash passwords
with bcrypt, so records can be copied verbatim. Users are matched by email:
existing emails are skipped (never overwritten), and imported users get fresh
auto-increment ids.

Usage:
    .venv/bin/python scripts/import_higgs_users.py         [--source /path/to/higgs_tts.db]         [--dest ./voxcpm2_tts.db]         [--skip-existing]   (default; use --update to refresh fields instead)

Run it again later to pick up new Higgs users (idempotent by email).
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

DEFAULT_SOURCE = "/home/tianye/Workspace/higgs-audio-v3-tts/higgs_tts.db"
DEFAULT_DEST = "./voxcpm2_tts.db"

USER_COLUMNS = [
    "email",
    "hashed_password",
    "full_name",
    "role",
    "is_active",
    "created_at",
    "updated_at",
]


def read_users(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT " + ", ".join(USER_COLUMNS) + " FROM users ORDER BY id"
    ).fetchall()
    return [dict(zip(USER_COLUMNS, row)) for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--dest", default=DEFAULT_DEST)
    parser.add_argument(
        "--update",
        action="store_true",
        help="update existing users with the Higgs values instead of skipping them",
    )
    parser.add_argument("--no-backup", action="store_true", help="do not back up the destination DB")
    args = parser.parse_args()

    source_path = Path(args.source)
    dest_path = Path(args.dest)
    if not source_path.exists():
        print(f"Error: source database not found: {source_path}", file=sys.stderr)
        return 1
    if not dest_path.exists():
        print(f"Error: destination database not found: {dest_path}", file=sys.stderr)
        return 1

    # Backup the destination before touching it.
    if not args.no_backup:
        backup = dest_path.with_name(dest_path.stem + ".pre-user-import.bak")
        shutil.copy2(dest_path, backup)
        print(f"Backed up destination to {backup}")

    src = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
    dst = sqlite3.connect(dest_path)

    users = read_users(src)
    src.close()

    placeholders = ", ".join("?" for _ in USER_COLUMNS)
    insert_sql = f"INSERT INTO users ({', '.join(USER_COLUMNS)}) VALUES ({placeholders})"
    update_sql = (
        "UPDATE users SET "
        + ", ".join(f"{col} = ?" for col in USER_COLUMNS)
        + " WHERE email = ?"
    )

    inserted: list[str] = []
    updated: list[str] = []
    skipped: list[str] = []
    with dst:
        for user in users:
            email = user["email"]
            exists = dst.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone()
            values = tuple(user[col] for col in USER_COLUMNS)
            if exists is None:
                dst.execute(insert_sql, values)
                inserted.append(email)
            elif args.update:
                dst.execute(update_sql, values + (email,))
                updated.append(email)
            else:
                skipped.append(email)

    dst.close()

    print(chr(10) + "Source users: " + str(len(users)))
    print(f"Inserted:    {len(inserted)}")
    if inserted:
        for email in inserted:
            print(f"  + {email}")
    print(f"Updated:     {len(updated)}")
    if updated:
        for email in updated:
            print(f"  ~ {email}")
    print(f"Skipped (already present): {len(skipped)}")
    if skipped:
        for email in skipped:
            print(f"  = {email}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
