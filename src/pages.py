"""Render a versioned static dashboard from the local model's saved forecast."""

from shutil import copyfile

from flask import render_template

from src.app import app, dashboard
from src.data import ROOT


def export_site():
    payload = dashboard()
    if payload is None:
        raise SystemExit("Run make repro-pls to build the snapshot before exporting the site.")
    for bank in payload["forecast"]["banks"]:
        bank.pop("close", None)
    output = ROOT / "docs"
    assets = output / "static"
    assets.mkdir(parents=True, exist_ok=True)
    for name in ("app.css", "app.js"):
        copyfile(ROOT / "static" / name, assets / name)
    with app.test_request_context():
        html = render_template("index.html", data=payload, static_prefix="./static/", public_export=True)
    (output / "index.html").write_text(html, encoding="utf-8")
    (output / ".nojekyll").touch()
    print(f"Exported GitHub Pages dashboard for {payload['forecast']['origin']} to {output.relative_to(ROOT)}.")


if __name__ == "__main__":
    export_site()
