"""
K230人脸识别系统 - 数据库模块
SQLite存储打卡记录和警告日志
"""

import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "attendance.db")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            timestamp DATETIME NOT NULL,
            confidence REAL DEFAULT 0.0,
            method TEXT DEFAULT 'face_recognition'
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS warning_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            type TEXT NOT NULL,
            timestamp DATETIME NOT NULL,
            detail TEXT DEFAULT '',
            severity TEXT DEFAULT 'warning'
        )
    """)
    conn.commit()
    conn.close()


def add_attendance(name, confidence=0.0, timestamp=None):
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db()
    conn.execute(
        "INSERT INTO attendance_records (name, timestamp, confidence) VALUES (?, ?, ?)",
        (name, timestamp, confidence),
    )
    conn.commit()
    record_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return record_id


def get_recent_attendance(limit=50):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM attendance_records ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def add_warning(wtype, detail="", severity="warning", timestamp=None):
    if timestamp is None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db()
    conn.execute(
        "INSERT INTO warning_logs (type, timestamp, detail, severity) VALUES (?, ?, ?, ?)",
        (wtype, timestamp, detail, severity),
    )
    conn.commit()
    record_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return record_id


def get_warnings(limit=50):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM warning_logs ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_stats():
    conn = get_db()
    today = datetime.now().strftime("%Y-%m-%d")
    total = conn.execute("SELECT COUNT(*) FROM attendance_records").fetchone()[0]
    today_count = conn.execute(
        "SELECT COUNT(*) FROM attendance_records WHERE timestamp LIKE ?",
        (today + "%",),
    ).fetchone()[0]
    warnings_today = conn.execute(
        "SELECT COUNT(*) FROM warning_logs WHERE timestamp LIKE ?",
        (today + "%",),
    ).fetchone()[0]
    unique_people = conn.execute(
        "SELECT COUNT(DISTINCT name) FROM attendance_records"
    ).fetchone()[0]
    conn.close()
    return {
        "total_records": total,
        "today_records": today_count,
        "today_warnings": warnings_today,
        "unique_people": unique_people,
    }


def clear_all():
    conn = get_db()
    conn.execute("DELETE FROM attendance_records")
    conn.execute("DELETE FROM warning_logs")
    conn.commit()
    conn.close()
