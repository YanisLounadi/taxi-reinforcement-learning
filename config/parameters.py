BRUTE_FORCE_PARAMS = {
    'max_steps_per_episode': 500
}

Q_LEARNING_DEFAULT_PARAMS = {
    'learning_rate': 0.5,
    'discount_factor': 0.9,
    'epsilon': 1.0,
    'epsilon_decay': 0.995,
    'epsilon_min': 0.01,
    'max_steps_per_episode': 500
}

Q_LEARNING_OPTIMIZED_PARAMS = {
    'learning_rate': 0.7,
    'discount_factor': 0.95,
    'epsilon': 1.0,
    'epsilon_decay': 0.9995,
    'epsilon_min': 0.01,
    'max_steps_per_episode': 500
}

TRAINING_PARAMS = {
    'default_train_episodes': 10000,
    'default_test_episodes': 100
}
