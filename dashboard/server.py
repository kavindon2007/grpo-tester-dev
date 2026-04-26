"""Cloud Arena Monitor — custom dashboard server.

Serves a polished single-page dashboard + JSON API for live training data.
"""

import json
from pathlib import Path
from flask import Flask, render_template, jsonify

app = Flask(__name__, template_folder="templates", static_folder="static")

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
STREAM_FILE = LOGS_DIR / "training_stream.jsonl"
SESSION_FILE = LOGS_DIR / "training_session.json"


def _load_stream():
    if not STREAM_FILE.exists():
        return []
    out = []
    with open(STREAM_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def _load_session():
    if not SESSION_FILE.exists():
        return {"total_episodes": 0, "total_steps": 0, "cascade_count": 0, "anaphylaxis_count": 0}
    return json.loads(SESSION_FILE.read_text(encoding="utf-8"))


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/latest")
def api_latest():
    stream = _load_stream()
    return jsonify(stream[-1] if stream else None)


@app.route("/api/stream")
def api_stream():
    return jsonify(_load_stream())


@app.route("/api/session")
def api_session():
    return jsonify(_load_session())


@app.route("/api/recent/<int:n>")
def api_recent(n):
    stream = _load_stream()
    return jsonify(stream[-n:] if stream else [])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8501, debug=False)
