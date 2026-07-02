"""
Flask dashboard for reviewing CashGuard alerts.
Serves event list, event detail, video clips, and system health.
"""

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, url_for

import yaml

log = logging.getLogger(__name__)


def create_app(config: dict, storage) -> Flask:
    app = Flask(__name__, template_folder="templates")
    app.config["SECRET_KEY"] = os.environ.get("CASHGUARD_DASHBOARD_SECRET", "dev-secret-change-me")

    clip_dir = Path(config.get("clip_dir", "/data/cashguard/clips"))

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        events = storage.get_all_events(limit=200)
        for evt in events:
            if evt.get("state_timeline"):
                try:
                    evt["timeline_parsed"] = json.loads(evt["state_timeline"])
                except (json.JSONDecodeError, TypeError):
                    evt["timeline_parsed"] = []
        return render_template("index.html", events=events)

    @app.route("/event/<event_id>")
    def event_detail(event_id: str):
        evt = storage.get_event(event_id)
        if evt is None:
            abort(404)
        if evt.get("state_timeline"):
            try:
                evt["timeline_parsed"] = json.loads(evt["state_timeline"])
            except (json.JSONDecodeError, TypeError):
                evt["timeline_parsed"] = []
        return render_template("review.html", event=evt)

    @app.route("/event/<event_id>/acknowledge", methods=["POST"])
    def acknowledge(event_id: str):
        note     = request.form.get("note", "")
        reviewer = request.form.get("reviewer", "dashboard")
        storage.acknowledge_event(event_id, note, reviewer)
        return redirect(url_for("event_detail", event_id=event_id))

    @app.route("/event/<event_id>/dismiss", methods=["POST"])
    def dismiss(event_id: str):
        note     = request.form.get("note", "")
        reviewer = request.form.get("reviewer", "dashboard")
        storage.dismiss_event(event_id, note, reviewer)
        return redirect(url_for("event_detail", event_id=event_id))

    @app.route("/health")
    def health():
        try:
            import psutil, shutil, time

            usage    = shutil.disk_usage(str(clip_dir))
            free_gb  = usage.free / 1_073_741_824
            used_gb  = (usage.total - usage.free) / 1_073_741_824
            alerts24 = storage.count_alerts_since(time.time() - 86_400)

            return jsonify({
                "status":          "ok",
                "alerts_24h":      alerts24,
                "storage_free_gb": round(free_gb, 2),
                "storage_used_gb": round(used_gb, 2),
                "cpu_percent":     psutil.cpu_percent(interval=0.5),
                "mem_percent":     psutil.virtual_memory().percent,
            })
        except Exception as exc:
            return jsonify({"status": "error", "detail": str(exc)}), 500

    @app.route("/clips/<path:filename>")
    def serve_clip(filename: str):
        # Security: resolve and verify path stays inside clip_dir
        requested = (clip_dir / filename).resolve()
        if not str(requested).startswith(str(clip_dir.resolve())):
            abort(403)
        if not requested.exists():
            abort(404)
        return send_file(str(requested), mimetype="video/mp4")

    return app


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="CashGuard dashboard")
    parser.add_argument("--config", default="/opt/cashguard/config/config.yaml")
    args = parser.parse_args()

    with open(args.config) as fh:
        config = yaml.safe_load(fh)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    from storage import Storage
    storage = Storage(config)

    dash_cfg = config.get("dashboard", {})
    host = dash_cfg.get("host", "0.0.0.0")
    port = dash_cfg.get("port", 5000)

    app = create_app(config, storage)
    log.info("Dashboard starting on %s:%d", host, port)
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
