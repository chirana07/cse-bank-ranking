"""Serve the run artifacts on the loopback interface."""

import json
import os

from flask import Flask, jsonify, render_template
from waitress import serve

from src.pls import ARTIFACTS
from src.data import ROOT

app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))


def dashboard():
    path = ARTIFACTS / "dashboard.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


@app.get("/")
def index():
    payload = dashboard()
    if payload is None:
        return render_template("pending.html"), 503
    return render_template("index.html", data=payload)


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
