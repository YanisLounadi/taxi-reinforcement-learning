from taxi_driver.benchmark import AgentRunConfig, config_from_payload, run_comparison, run_single_benchmark


def test_single_benchmark_returns_evaluation_metrics():
    config = AgentRunConfig(
        name="smoke_q",
        algorithm="q_learning",
        training_episodes=12,
        evaluation_episodes=3,
        max_steps=30,
        seed=3,
        prefer_gymnasium=False,
    )

    result = run_single_benchmark(config)

    assert result["name"] == "smoke_q"
    assert result["episodes_trained"] == 12
    assert result["evaluation"]["episode_count"] == 3
    assert result["sample_episode"]


def test_run_comparison_handles_multiple_configs():
    configs = [
        AgentRunConfig(
            name="random_smoke",
            algorithm="random",
            training_episodes=0,
            evaluation_episodes=2,
            max_steps=20,
            seed=4,
            prefer_gymnasium=False,
        ),
        AgentRunConfig(
            name="sarsa_smoke",
            algorithm="sarsa",
            training_episodes=8,
            evaluation_episodes=2,
            max_steps=20,
            seed=4,
            prefer_gymnasium=False,
        ),
    ]

    payload = run_comparison(configs)

    assert len(payload["results"]) == 2
    assert payload["total_duration_s"] >= 0


def test_deep_q_learning_benchmark_smoke():
    config = AgentRunConfig(
        name="smoke_dqn",
        algorithm="deep_q_learning",
        training_episodes=4,
        evaluation_episodes=1,
        max_steps=10,
        seed=6,
        hidden_size=8,
        batch_size=2,
        replay_capacity=20,
        warmup_steps=1,
        train_every=1,
        prefer_gymnasium=False,
    )

    result = run_single_benchmark(config)

    assert result["name"] == "smoke_dqn"
    assert result["evaluation"]["episode_count"] == 1
    assert result["learned_state_count"] > 0


def test_config_from_payload_parses_false_string():
    config = config_from_payload({"prefer_gymnasium": "false"})

    assert config.prefer_gymnasium is False
