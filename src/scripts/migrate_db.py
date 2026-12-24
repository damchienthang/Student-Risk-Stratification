import os
import sqlite3
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.core.database import create_db_and_tables

db_path = os.path.join(BASE_DIR, "data", "processed", "database.db")


def migrate():
    # Ensure SQLModel tables (users, student_risk, inference_logs) exist
    create_db_and_tables()

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Keep users table backward-compatible if an older DB file is loaded
    cursor.execute("PRAGMA table_info(users)")
    columns = [row[1] for row in cursor.fetchall()]
    if "email" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN email TEXT")
    if "is_external" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN is_external BOOLEAN DEFAULT 0")
    if "phone_number" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN phone_number TEXT")
    if "is_active" not in columns:
        cursor.execute("ALTER TABLE users ADD COLUMN is_active BOOLEAN DEFAULT 1")

    # Sync inference_logs DDL (11 columns + FK user_id -> users.id)
    cursor.execute("PRAGMA table_info(inference_logs)")
    inf_cols = [row[1] for row in cursor.fetchall()]
    if not inf_cols:
        cursor.execute(
            """
            CREATE TABLE inference_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER REFERENCES users(id),
                timestamp VARCHAR NOT NULL,
                dataset_mode VARCHAR NOT NULL DEFAULT 'oulad',
                model_used VARCHAR NOT NULL DEFAULT 'lightgbm',
                avg_score FLOAT NOT NULL DEFAULT 0.0,
                total_clicks INTEGER NOT NULL DEFAULT 0,
                risk_level INTEGER NOT NULL,
                risk_label VARCHAR NOT NULL,
                confidence FLOAT NOT NULL,
                input_summary TEXT
            )
            """
        )

    conn.commit()
    conn.close()
    print("Database migration completed successfully.")


if __name__ == "__main__":
    migrate()
