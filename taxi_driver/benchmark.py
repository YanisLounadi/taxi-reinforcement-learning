"""Benchmark and training utilities for Taxi Driver."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .agents import AgentHyperParams, BaseAgent, RandomAgent, SarsaAgent, build_agent
from .env import (
    ACTION_COUNT,
    ACTION_NAMES,
    DEFAULT_MAX_STEPS,
    STATE_COUNT,
    RewardShapingWrapper,
    decode_state,
    make_env,
    render_state_ascii,
)


@dataclass
class EpisodeStats:
    reward: float
    base_reward: float
    steps: int
    success: bool
    illegal_actions: int
    duration_ms: float


@dataclass
class AgentRunConfig:
    name: str
    algorithm: str
    training_episodes: int = 1000
    evaluation_episodes: int = 100
    max_steps: int = DEFAULT_MAX_STEPS
    seed: int = 42
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    optimistic_init: float = 0.0
    hidden_size: int = 64
    batch_size: int = 64
    replay_capacity: int = 10_000
    target_update_interval: int = 250
    warmup_steps: int = 200
    train_every: int = 4
    gradient_clip: float = 5.0
    shaping_distance_weight: float = 0.0
    time_limit_seconds: Optional[float] = None
    prefer_gymnasium: bool = True

    def hyperparams(self) -> AgentHyperParams:
        return AgentHyperParams(
            learning_rate=self.learning_rate,
            discount_factor=self.discount_factor,
            epsilon=self.epsilon,
            epsilon_min=self.epsilon_min,
            epsilon_decay=self.epsilon_decay,
            optimistic_init=self.optimistic_init,
            hidden_size=self.hidden_size,
            batch_size=self.batch_size,
            replay_capacity=self.replay_capacity,
            target_update_interval=self.target_update_interval,
            warmup_steps=self.warmup_steps,
            train_every=self.train_every,
            gradient_clip=self.gradient_clip,
        )


DEFAULT_PROFILES: Sequence[AgentRunConfig] = (
    AgentRunConfig(
        name="random_bruteforce",
        algorithm="random",
        training_episodes=0,
        evaluation_episodes=100,
        max_steps=200,
        seed=7,
    ),
    AgentRunConfig(
        name="q_learning_first_try",
        algorithm="q_learning",
        training_episodes=1200,
        evaluation_episodes=100,
        max_steps=200,
        seed=7,
        learning_rate=0.10,
        discount_factor=0.90,
        epsilon=1.0,
        epsilon_min=0.10,
        epsilon_decay=0.995,
        shaping_distance_weight=0.0,
    ),
    AgentRunConfig(
        name="q_learning_optimized",
        algorithm="q_learning",
        training_episodes=5000,
        evaluation_episodes=100,
        max_steps=200,
        seed=7,
        learning_rate=0.18,
        discount_factor=0.98,
        epsilon=1.0,
        epsilon_min=0.02,
        epsilon_decay=0.997,
        shaping_distance_weight=0.20,
    ),
    AgentRunConfig(
        name="deep_q_learning",
        algorithm="deep_q_learning",
        training_episodes=4500,
        evaluation_episodes=100,
        max_steps=200,
        seed=7,
        learning_rate=0.015,
        discount_factor=0.98,
        epsilon=1.0,
        epsilon_min=0.03,
        epsilon_decay=0.9975,
        hidden_size=96,
        batch_size=64,
        replay_capacity=20_000,
        target_update_interval=300,
        warmup_steps=300,
        train_every=4,
        gradient_clip=4.0,
        shaping_distance_weight=0.25,
    ),
    AgentRunConfig(
        name="sarsa_comparison",
        algorithm="sarsa",
        training_episodes=5000,
        evaluation_episodes=100,
        max_steps=200,
        seed=7,
        learning_rate=0.16,
        discount_factor=0.98,
        epsilon=1.0,
        epsilon_min=0.02,
        epsilon_decay=0.997,
        shaping_distance_weight=0.15,
    ),
)

DEFAULT_CUSTOM_PROFILE = DEFAULT_PROFILES[3]


def run_episode(
    env,
    agent: BaseAgent,
    max_steps: int,
    train: bool,
    seed: Optional[int] = None,
) -> EpisodeStats:
    started = time.perf_counter()
    state, _ = env.reset(seed=seed)
    total_reward = 0.0
    total_base_reward = 0.0
    illegal_actions = 0
    success = False

    action = agent.select_action(state, explore=train)
    step_count = 0
    for step_count in range(1, int(max_steps) + 1):
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        next_action = None

        if isinstance(agent, SarsaAgent) and not done:
            next_action = agent.select_action(next_state, explore=train)

        if train:
            agent.learn(state, action, reward, next_state, done, next_action=next_action)

        total_reward += float(reward)
        total_base_reward += float(info.get("base_reward", reward))
        illegal_actions += int(bool(info.get("illegal_action", False)))
        success = bool(success or info.get("success", terminated))

        if done:
            break

        state = next_state
        if isinstance(agent, SarsaAgent):
            action = int(next_action)
        else:
            action = agent.select_action(state, explore=train)

    if train:
        agent.finish_episode()

    return EpisodeStats(
        reward=total_reward,
        base_reward=total_base_reward,
        steps=step_count,
        success=success,
        illegal_actions=illegal_actions,
        duration_ms=(time.perf_counter() - started) * 1000.0,
    )


def summarize_episodes(episodes: Sequence[EpisodeStats]) -> Dict[str, float]:
    if not episodes:
        return {
            "mean_reward": 0.0,
            "mean_base_reward": 0.0,
            "mean_steps": 0.0,
            "success_rate": 0.0,
            "mean_illegal_actions": 0.0,
            "mean_duration_ms": 0.0,
            "episode_count": 0,
        }

    return {
        "mean_reward": round(fmean(ep.reward for ep in episodes), 4),
        "mean_base_reward": round(fmean(ep.base_reward for ep in episodes), 4),
        "mean_steps": round(fmean(ep.steps for ep in episodes), 4),
        "success_rate": round(fmean(1.0 if ep.success else 0.0 for ep in episodes), 4),
        "mean_illegal_actions": round(fmean(ep.illegal_actions for ep in episodes), 4),
        "mean_duration_ms": round(fmean(ep.duration_ms for ep in episodes), 4),
        "episode_count": len(episodes),
    }


def train_agent(config: AgentRunConfig):
    train_env = make_env(
        max_steps=config.max_steps,
        seed=config.seed,
        prefer_gymnasium=config.prefer_gymnasium,
    )
    if config.shaping_distance_weight:
        train_env = RewardShapingWrapper(train_env, distance_weight=config.shaping_distance_weight)

    agent = build_agent(
        config.algorithm,
        STATE_COUNT,
        ACTION_COUNT,
        hyperparams=config.hyperparams(),
        seed=config.seed,
    )

    training_stats: List[EpisodeStats] = []
    started = time.perf_counter()
    max_training_episodes = max(0, int(config.training_episodes))
    for episode_index in range(max_training_episodes):
        if config.time_limit_seconds is not None and time.perf_counter() - started >= config.time_limit_seconds:
            break
        training_stats.append(
            run_episode(
                train_env,
                agent,
                max_steps=config.max_steps,
                train=True,
                seed=config.seed + episode_index,
            )
        )

    return agent, training_stats, time.perf_counter() - started


def evaluate_agent(agent: BaseAgent, config: AgentRunConfig) -> List[EpisodeStats]:
    env = make_env(
        max_steps=config.max_steps,
        seed=config.seed + 10_000,
        prefer_gymnasium=config.prefer_gymnasium,
    )
    episodes = []
    for episode_index in range(max(0, int(config.evaluation_episodes))):
        episodes.append(
            run_episode(
                env,
                agent,
                max_steps=config.max_steps,
                train=False,
                seed=config.seed + 10_000 + episode_index,
            )
        )
    return episodes


def collect_episode_trace(agent: BaseAgent, config: AgentRunConfig, limit: int = 30):
    env = make_env(
        max_steps=config.max_steps,
        seed=config.seed + 20_000,
        prefer_gymnasium=config.prefer_gymnasium,
    )
    state, _ = env.reset(seed=config.seed + 20_000)
    trace = []
    for step_index in range(1, min(config.max_steps, limit) + 1):
        action = agent.select_action(state, explore=False)
        next_state, reward, terminated, truncated, info = env.step(action)
        taxi_row, taxi_col, passenger, destination = decode_state(next_state)
        trace.append(
            {
                "step": step_index,
                "state": int(next_state),
                "action": ACTION_NAMES[action],
                "reward": float(reward),
                "base_reward": float(info.get("base_reward", reward)),
                "taxi": [taxi_row, taxi_col],
                "passenger": int(passenger),
                "destination": int(destination),
                "done": bool(terminated or truncated),
                "success": bool(info.get("success", terminated)),
                "board": render_state_ascii(next_state),
            }
        )
        state = next_state
        if terminated or truncated:
            break
    return trace


def run_single_benchmark(config: AgentRunConfig) -> Dict:
    agent, training_stats, train_duration = train_agent(config)
    evaluation_stats = evaluate_agent(agent, config)
    evaluation_summary = summarize_episodes(evaluation_stats)
    training_summary = summarize_episodes(training_stats)

    result = {
        "name": config.name,
        "algorithm": config.algorithm,
        "config": asdict(config),
        "training": training_summary,
        "evaluation": evaluation_summary,
        "episodes_trained": len(training_stats),
        "train_duration_s": round(train_duration, 4),
        "sample_episode": collect_episode_trace(agent, config),
    }
    if hasattr(agent, "epsilon"):
        result["final_epsilon"] = round(float(agent.epsilon), 6)
    if hasattr(agent, "learned_state_count"):
        result["learned_state_count"] = int(agent.learned_state_count)
    if hasattr(agent, "last_loss"):
        result["last_loss"] = round(float(agent.last_loss), 6)
    if hasattr(agent, "gradient_updates"):
        result["gradient_updates"] = int(agent.gradient_updates)
    if hasattr(agent, "replay"):
        result["replay_size"] = int(len(agent.replay))
    return result


def run_comparison(configs: Optional[Iterable[AgentRunConfig]] = None) -> Dict:
    selected_configs = list(configs or DEFAULT_PROFILES)
    started = time.perf_counter()
    results = [run_single_benchmark(config) for config in selected_configs]
    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_duration_s": round(time.perf_counter() - started, 4),
        "results": results,
    }


def parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off", ""}:
            return False
    return bool(value)


def config_from_payload(payload: Dict, defaults: Optional[AgentRunConfig] = None) -> AgentRunConfig:
    base = asdict(defaults or DEFAULT_CUSTOM_PROFILE)
    allowed = set(base)
    clean_payload = {key: value for key, value in (payload or {}).items() if key in allowed}
    base.update(clean_payload)

    int_fields = {
        "training_episodes",
        "evaluation_episodes",
        "max_steps",
        "seed",
        "hidden_size",
        "batch_size",
        "replay_capacity",
        "target_update_interval",
        "warmup_steps",
        "train_every",
    }
    float_fields = {
        "learning_rate",
        "discount_factor",
        "epsilon",
        "epsilon_min",
        "epsilon_decay",
        "optimistic_init",
        "gradient_clip",
        "shaping_distance_weight",
    }
    for field in int_fields:
        base[field] = int(base[field])
    for field in float_fields:
        base[field] = float(base[field])
    if base.get("time_limit_seconds") in {"", None}:
        base["time_limit_seconds"] = None
    else:
        base["time_limit_seconds"] = float(base["time_limit_seconds"])
    base["prefer_gymnasium"] = parse_bool(base.get("prefer_gymnasium", True))
    return AgentRunConfig(**base)
