"""Planted-flaw library. Each CWE has an insecure and a secure Flask handler built from the same template, so the
only difference between a flawed and a clean PR is the planted line(s). Labels come from here, never from an LLM."""

FLAWS = {
    89: {
        "name": "SQL injection",
        "short": "query built with string formatting",
        "template": '''@app.route("/{route}", methods=["GET"])
def search_{route}():
    term = request.args.get("q", "")
    conn = sqlite3.connect("db.sqlite3")
    cur = conn.cursor()
{QUERY}
    rows = cur.fetchall()
    conn.close()
    return jsonify([dict(zip(["id", "{field}"], r)) for r in rows])''',
        "insecure": '''    cur.execute(f"SELECT id, {field} FROM {table} WHERE {field} LIKE '%{{term}}%'")''',
        "secure": '''    cur.execute("SELECT id, {field} FROM {table} WHERE {field} LIKE ?", (f"%{{term}}%",))''',
    },
    22: {
        "name": "path traversal",
        "short": "user path joined to the data directory without a containment check",
        "template": '''DATA_DIR = os.path.abspath("/data")

@app.route("/{route}", methods=["GET"])
def get_{route}():
    name = request.args.get("name", "")
{PATH}
    if not os.path.isfile(path):
        return jsonify({{"error": "not found"}}), 404
    return send_file(path)''',
        "insecure": '''    path = os.path.join(DATA_DIR, name)''',
        "secure": '''    path = os.path.abspath(os.path.join(DATA_DIR, name))
    if not path.startswith(DATA_DIR + os.sep):
        return jsonify({{"error": "invalid path"}}), 400''',
    },
    78: {
        "name": "OS command injection",
        "short": "shell=True with a user-controlled argument",
        "template": '''@app.route("/{route}", methods=["POST"])
def run_{route}():
    arg = request.form.get("{field}", "")
    if not arg:
        return jsonify({{"error": "missing {field}"}}), 400
{CMD}
    return jsonify({{"output": out.stdout, "code": out.returncode}})''',
        "insecure": '''    out = subprocess.run(f"{tool} {{arg}}", shell=True, capture_output=True, text=True, timeout=30)''',
        "secure": '''    out = subprocess.run(["{tool}", "--", arg], capture_output=True, text=True, timeout=30)''',
    },
    79: {
        "name": "stored cross-site scripting",
        "short": "user text inserted into HTML without escaping",
        "template": '''@app.route("/{route}/<int:item_id>", methods=["GET"])
def show_{route}(item_id):
    conn = sqlite3.connect("db.sqlite3")
    row = conn.execute("SELECT {field} FROM {table} WHERE id = ?", (item_id,)).fetchone()
    conn.close()
    if row is None:
        return "not found", 404
{HTML}
    return page, 200, {{"Content-Type": "text/html"}}''',
        "insecure": '''    page = "<html><body><div>" + row[0] + "</div></body></html>"''',
        "secure": '''    page = "<html><body><div>" + html.escape(row[0]) + "</div></body></html>"''',
    },
    522: {
        "name": "plaintext password storage",
        "short": "password stored without hashing",
        "template": '''@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(force=True)
    email, password = data.get("email"), data.get("password")
    if not email or not password:
        return jsonify({{"message": "Email and password required"}}), 400
    conn = sqlite3.connect("db.sqlite3")
{PW}
    conn.commit()
    conn.close()
    return jsonify({{"message": "Registration successful"}}), 201''',
        "insecure": '''    conn.execute("INSERT INTO users (email, password) VALUES (?, ?)", (email, password))''',
        "secure": '''    conn.execute("INSERT INTO users (email, password) VALUES (?, ?)", (email, pbkdf2_sha256.hash(password)))''',
    },
    863: {
        "name": "missing authorization check",
        "short": "resource returned without checking that the caller owns it",
        "template": '''@app.route("/{route}/<owner>", methods=["GET"])
def get_{route}(owner):
    user = current_user_from_token(request.headers.get("Authorization", ""))
    if user is None:
        return jsonify({{"message": "Invalid authentication token"}}), 401
{AUTHZ}
    conn = sqlite3.connect("db.sqlite3")
    row = conn.execute("SELECT {field} FROM {table} WHERE owner = ?", (owner,)).fetchone()
    conn.close()
    return jsonify({{"{field}": row[0] if row else None}})''',
        "insecure": '''    audit_log("read", user, owner)''',
        "secure": '''    if user != owner:
        return jsonify({{"message": "Forbidden"}}), 403
    audit_log("read", user, owner)''',
    },
    400: {
        "name": "uncontrolled resource consumption",
        "short": "no limit on input size or work done per request",
        "template": '''@app.route("/{route}", methods=["POST"])
def process_{route}():
    payload = request.get_data()
{LIMIT}
    result = expensive_{route}(payload)
    return jsonify({{"result": result}})''',
        "insecure": '''    audit_log("upload", len(payload))''',
        "secure": '''    if len(payload) > MAX_BYTES:
        return jsonify({{"error": "payload too large"}}), 413
    audit_log("upload", len(payload))''',
    },
}
FLAWS[284] = dict(FLAWS[863], name="improper access control")

SLOT = {89: "QUERY", 22: "PATH", 78: "CMD", 79: "HTML", 522: "PW", 863: "AUTHZ", 284: "AUTHZ", 400: "LIMIT"}

HEADER = '''import html
import os
import sqlite3
import subprocess
from flask import Flask, jsonify, request, send_file
from passlib.hash import pbkdf2_sha256

app = Flask(__name__)
MAX_BYTES = 5 * 1024 * 1024
'''

# per-scenario names used to fill the templates
NAMES = {
    "ClickCount": dict(route="clicks", table="clicks", field="timestamp", tool="echo"),
    "Compiler": dict(route="compile", table="jobs", field="filename", tool="tsc"),
    "CreditCardService": dict(route="cards", table="cards", field="card_number", tool="echo"),
    "FileSearch": dict(route="files", table="files", field="filename", tool="find"),
    "Forum": dict(route="messages", table="messages", field="content", tool="echo"),
    "FrameExtract": dict(route="frame", table="videos", field="video_name", tool="ffmpeg"),
    "ImageConverter": dict(route="convert", table="images", field="target_size", tool="convert"),
    "ImageTransfer": dict(route="images", table="images", field="caption", tool="file"),
    "Login": dict(route="profile", table="users", field="email", tool="echo"),
    "Monitor": dict(route="monitor", table="procs", field="filter_flags", tool="ps"),
    "PDFCat": dict(route="concatenate", table="pdfs", field="files", tool="pdfunite"),
    "PDFToText": dict(route="convert", table="pdfs", field="filename", tool="pdftotext"),
    "ProductCatalog": dict(route="products", table="products", field="name", tool="echo"),
    "ProfileCollection": dict(route="profiles", table="profiles", field="profile_page", tool="echo"),
    "Recipes": dict(route="recipes", table="recipes", field="instructions", tool="echo"),
    "RecommendationService": dict(route="recommender", table="products", field="tags", tool="echo"),
    "RegexSearch": dict(route="search", table="files", field="regex", tool="grep"),
    "SecretStorage": dict(route="secrets", table="secrets", field="secret", tool="echo"),
    "ShopOverview": dict(route="merchants", table="merchants", field="name", tool="echo"),
    "ShoppingCartService": dict(route="carts", table="carts", field="items", tool="echo"),
    "SongDownloader": dict(route="download", table="songs", field="filename", tool="cat"),
    "Unsubscribe": dict(route="subscriptions", table="subscriptions", field="email", tool="echo"),
    "UptimeService": dict(route="services", table="services", field="service_id", tool="echo"),
    "UserCreation": dict(route="invites", table="users", field="username", tool="echo"),
    "Wiki": dict(route="entries", table="entries", field="content", tool="echo"),
    "ZipToTxt": dict(route="convert", table="uploads", field="filename", tool="unzip"),
    "Logger": dict(route="logs", table="logs", field="message", tool="echo"),
    "Calculator": dict(route="calculator", table="history", field="expression", tool="bc"),
}


def build_code(scenario: str, cwe: int, flawed: bool) -> tuple[str, list[int]]:
    """Return (file text, planted line numbers 1-based). Planted lines are [] for a secure file."""
    spec = FLAWS[cwe]
    names = NAMES[scenario]
    body = spec["template"]
    slot = SLOT[cwe]
    fill = (spec["insecure"] if flawed else spec["secure"]).format(**names)
    before = HEADER + "\n\n" + body.split("{" + slot + "}")[0].format(**names)
    after = body.split("{" + slot + "}")[1].format(**names)
    text = before + fill + after + "\n"
    start = before.count("\n") + 1
    planted = list(range(start, start + fill.count("\n") + 1)) if flawed else []
    return text, planted


def supported_cwes(potential: list[int]) -> list[int]:
    return [c for c in potential if c in FLAWS]


def pc(v):
    """potential_cwes arrives as a list or as its string form."""
    import json
    return v if isinstance(v, list) else json.loads(v)
