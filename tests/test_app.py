from taxi_driver.app import create_app


def test_defaults_endpoint_returns_profiles():
    app = create_app()

    response = app.test_client().get("/api/defaults")

    assert response.status_code == 200
    assert response.get_json()["profiles"]


def test_benchmark_endpoint_runs_custom_config():
    app = create_app()
    client = app.test_client()

    response = client.post(
        "/api/benchmark",
        json={
            "mode": "custom",
            "compare": False,
            "config": {
                "name": "api_smoke",
                "algorithm": "q_learning",
                "training_episodes": 6,
                "evaluation_episodes": 2,
                "max_steps": 20,
                "seed": 5,
                "prefer_gymnasium": False,
            },
        },
    )

    payload = response.get_json()
    assert response.status_code == 200
    assert payload["results"][0]["name"] == "api_smoke"
    assert payload["results"][0]["evaluation"]["episode_count"] == 2


def test_benchmark_endpoint_runs_deep_q_learning_config():
    app = create_app()
    client = app.test_client()

    response = client.post(
        "/api/benchmark",
        json={
            "mode": "custom",
            "compare": False,
            "config": {
                "name": "api_dqn_smoke",
                "algorithm": "deep_q_learning",
                "training_episodes": 3,
                "evaluation_episodes": 1,
                "max_steps": 10,
                "seed": 8,
                "hidden_size": 8,
                "batch_size": 2,
                "replay_capacity": 20,
                "warmup_steps": 1,
                "train_every": 1,
                "prefer_gymnasium": False,
            },
        },
    )

    payload = response.get_json()
    assert response.status_code == 200
    assert payload["results"][0]["algorithm"] == "deep_q_learning"
    assert payload["results"][0]["evaluation"]["episode_count"] == 1
