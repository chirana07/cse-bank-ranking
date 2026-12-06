"""Serve the run artifacts on the loopback interface."""

import json
import os

from flask import Flask, jsonify, send_from_directory
from waitress import serve

from src.pls import ARTIFACTS
from src.data import ROOT

SITE = ROOT / "docs"
app = Flask(__name__, static_folder=str(SITE / "static"))


def dashboard():
    path = ARTIFACTS / "dashboard.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


@app.get("/")
@app.get("/index.html")
def index():
    return send_from_directory(SITE, "index.html")


@app.get("/earlier-pls.html")
def pls_study():
    return send_from_directory(SITE, "earlier-pls.html")


@app.get("/api/forecast")
def forecast():
    payload = dashboard()
    if payload is None:
        return jsonify(error="Build the PLS artifacts with make repro-pls"), 503
    return jsonify(model=payload["selected"]["model"], horizon=payload["selected"]["horizon"],
                   forecast=payload["forecast"])


@app.get("/health")
def health():
    return (jsonify(ready=False), 503) if dashboard() is None else jsonify(ready=True)


if __name__ == "__main__":
    serve(app, host="127.0.0.1", port=int(os.environ.get("CSE_RANKING_PORT", 8768)), threads=4)
