from taxi_driver.agents import AgentHyperParams, DeepQLearningAgent, QLearningAgent, SarsaAgent, build_agent


def test_build_agent_accepts_supported_algorithms():
    assert build_agent("random", 500, 6).name == "random"
    assert build_agent("q_learning", 500, 6).name == "q_learning"
    assert build_agent("sarsa", 500, 6).name == "sarsa"
    assert build_agent("deep_q_learning", 500, 6).name == "deep_q_learning"


def test_q_learning_update_changes_q_value():
    agent = QLearningAgent(500, 6, AgentHyperParams(learning_rate=0.5, discount_factor=0.9), seed=1)

    agent.learn(state=1, action=2, reward=10, next_state=3, done=True)

    assert agent.q_table[1, 2] == 5


def test_sarsa_update_uses_next_action_value():
    params = AgentHyperParams(learning_rate=1.0, discount_factor=0.5)
    agent = SarsaAgent(500, 6, params, seed=1)
    agent.q_table[3, 4] = 8

    agent.learn(state=1, action=2, reward=2, next_state=3, done=False, next_action=4)

    assert agent.q_table[1, 2] == 6


def test_deep_q_learning_updates_network_from_replay():
    params = AgentHyperParams(
        learning_rate=0.01,
        discount_factor=0.9,
        batch_size=2,
        replay_capacity=10,
        warmup_steps=1,
        train_every=1,
        target_update_interval=5,
    )
    agent = DeepQLearningAgent(500, 6, params, seed=1)
    before = agent.w2.copy()

    agent.learn(state=1, action=2, reward=1, next_state=3, done=False)
    agent.learn(state=2, action=1, reward=-1, next_state=4, done=True)

    assert agent.gradient_updates == 1
    assert not (agent.w2 == before).all()
