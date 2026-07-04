"""Flask web interface for local Taxi Driver experiments."""

from __future__ import annotations

from dataclasses import asdict

from flask import Flask, jsonify, render_template, request

from .benchmark import DEFAULT_CUSTOM_PROFILE, DEFAULT_PROFILES, config_from_payload, run_comparison


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/defaults")
    def defaults():
        return jsonify(
            {
                "profiles": [asdict(profile) for profile in DEFAULT_PROFILES],
                "default": asdict(DEFAULT_CUSTOM_PROFILE),
            }
        )

    @app.post("/api/benchmark")
    def benchmark():
        payload = request.get_json(silent=True) or {}
        mode = payload.get("mode", "custom")
        compare = bool(payload.get("compare", True))

        if mode == "time_limited":
            seconds = float(payload.get("time_limit_seconds", 5))
            config = config_from_payload(payload.get("config", {}), defaults=DEFAULT_CUSTOM_PROFILE)
            config.time_limit_seconds = seconds
            config.training_episodes = max(config.training_episodes, 1_000_000)
            config.name = f"{config.algorithm}_time_limited"
            configs = [config]
        elif compare:
            profile_payloads = payload.get("profiles")
            if profile_payloads:
                configs = [
                    config_from_payload(item, defaults=DEFAULT_PROFILES[min(index, len(DEFAULT_PROFILES) - 1)])
                    for index, item in enumerate(profile_payloads)
                ]
            else:
                configs = list(DEFAULT_PROFILES)
        else:
            configs = [config_from_payload(payload.get("config", {}), defaults=DEFAULT_CUSTOM_PROFILE)]

        return jsonify(run_comparison(configs))

    return app
