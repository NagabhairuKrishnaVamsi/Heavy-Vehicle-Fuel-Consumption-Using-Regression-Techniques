"""
auth.py - simple, secure user store (SQLite + salted PBKDF2 hashes) and
per-user prediction history for the Streamlit app.
"""
import hashlib
import json
import os
import re
import secrets
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "users.db")


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.execute("""CREATE TABLE IF NOT EXISTS users(
        username TEXT PRIMARY KEY, full_name TEXT, email TEXT UNIQUE,
        salt TEXT, pw_hash TEXT, created_at TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, created_at TEXT,
        vehicle_type TEXT, inputs TEXT, prediction REAL)""")
    return c


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()


def validate_signup(full_name, username, email, pw, pw2):
    if not all([full_name.strip(), username.strip(), email.strip(), pw]):
        return "All fields are required."
    if not re.fullmatch(r"[A-Za-z0-9_.]{3,20}", username):
        return "Username must be 3-20 characters (letters, digits, _ or .)."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return "Please enter a valid email address."
    if len(pw) < 6 or not re.search(r"\d", pw) or not re.search(r"[A-Za-z]", pw):
        return "Password must be at least 6 characters and contain letters and numbers."
    if pw != pw2:
        return "Passwords do not match."
    return None


def create_user(full_name, username, email, password):
    c = _conn()
    try:
        if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            return False, "Username already exists."
        if c.execute("SELECT 1 FROM users WHERE email=?", (email.lower(),)).fetchone():
            return False, "Email is already registered."
        salt = secrets.token_hex(16)
        c.execute("INSERT INTO users VALUES(?,?,?,?,?,?)",
                  (username, full_name.strip(), email.lower().strip(), salt, _hash(password, salt),
                   datetime.now().isoformat(timespec="seconds")))
        c.commit()
        return True, "Account created successfully. Please log in."
    finally:
        c.close()


def authenticate(username, password):
    c = _conn()
    try:
        row = c.execute("SELECT full_name, salt, pw_hash FROM users WHERE username=? OR email=?",
                        (username, username.lower())).fetchone()
        if row and secrets.compare_digest(_hash(password, row[1]), row[2]):
            uname = c.execute("SELECT username FROM users WHERE username=? OR email=?",
                              (username, username.lower())).fetchone()[0]
            return {"username": uname, "full_name": row[0]}
        return None
    finally:
        c.close()


def save_prediction(username, vehicle_type, inputs: dict, prediction: float):
    c = _conn()
    c.execute("INSERT INTO history(username, created_at, vehicle_type, inputs, prediction) VALUES(?,?,?,?,?)",
              (username, datetime.now().isoformat(timespec="seconds"), vehicle_type,
               json.dumps(inputs, default=float), float(prediction)))
    c.commit()
    c.close()


def get_history(username):
    c = _conn()
    rows = c.execute("SELECT created_at, vehicle_type, inputs, prediction FROM history "
                     "WHERE username=? ORDER BY id DESC", (username,)).fetchall()
    c.close()
    return rows


def clear_history(username):
    c = _conn()
    c.execute("DELETE FROM history WHERE username=?", (username,))
    c.commit()
    c.close()
