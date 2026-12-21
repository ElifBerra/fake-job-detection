"""
Sorgu gecmisi veritabani (SQLite).
SQLite Python ile birlikte gelir: sunucu kurmak gerekmez,
tum kayitlar tek bir dosyada (data/history.db) tutulur.

BU DOSYADA NE VAR: add_query (kaydet), list_queries (listele), delete_query (tek sil), clear_queries (hepsini sil).
Veritabani yerel bir dosyadir (data/history.db); internet gerekmez.
"""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

# Veritabani dosyasi data/ klasorunde durur (git'e gonderilmez)
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "history.db"


def _connect():
    """Veritabanina baglanir, tablo yoksa olusturur."""
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    # Sonuclara sutun adiyla erisebilmek icin (kayit["title"] gibi)
    conn.row_factory = sqlite3.Row
    # Her satir bir sorguyu temsil eder
    conn.execute("""
        CREATE TABLE IF NOT EXISTS queries (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at      TEXT,
            title           TEXT,
            location        TEXT,
            company_profile TEXT,
            description     TEXT,
            requirements    TEXT,
            benefits        TEXT,
            has_logo        INTEGER,
            has_questions   INTEGER,
            telecommuting   INTEGER,
            model_name      TEXT,
            prediction      INTEGER,
            fake_prob       REAL,
            threshold       REAL
        )
    """)
    # Eski veritabaninda threshold sutunu yoksa eklenir (eski kayitlarda bos kalir, 0.5 sayilir)
    columns = [row["name"] for row in conn.execute("PRAGMA table_info(queries)")]
    if "threshold" not in columns:
        conn.execute("ALTER TABLE queries ADD COLUMN threshold REAL")
    return conn


def add_query(record):
    """Yeni bir sorguyu kaydeder ve kaydin numarasini dondurur."""
    record = {**record, "created_at": datetime.now().strftime("%d.%m.%Y %H:%M")}
    columns = ", ".join(record)
    # ? isaretleri degerleri guvenli sekilde ekler (SQL injection onlemi)
    marks = ", ".join("?" for _ in record)
    with closing(_connect()) as conn, conn:
        cursor = conn.execute(
            f"INSERT INTO queries ({columns}) VALUES ({marks})",
            list(record.values()),
        )
        return cursor.lastrowid


def list_queries():
    """Tum sorgulari eskiden yeniye dogru listeler (chat sirasi)."""
    with closing(_connect()) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM queries ORDER BY id")]


def delete_query(query_id):
    """Tek bir sorguyu siler."""
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM queries WHERE id = ?", (query_id,))


def clear_queries():
    """Tum gecmisi siler."""
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM queries")
