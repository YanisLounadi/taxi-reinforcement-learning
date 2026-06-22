from __future__ import annotations

from taxi_driver.agents.tabular import TabularAgent


class MonteCarloAgent(TabularAgent, name="montecarlo"):
    """On-policy first-visit Monte Carlo control with epsilon-greedy exploration.

    Unlike TD methods, updates happen only at the end of each episode, once
    the actual return G is known — no bootstrapping on Q estimates. Uses a
    constant step size (``alpha``) rather than a running average of returns:
    the epsilon-greedy policy keeps improving during training, so recent
    episodes matter more than early (near-random) ones.
    """

    def __init__(self, env, config) -> None:
        super().__init__(env, config)
        self._trajectory: list[tuple[int, int, float]] = []

    def _update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        **kwargs,
    ) -> None:
        # No per-step learning: just record the transition for _end_episode.
        self._trajectory.append((state, action, reward))

    def _end_episode(self) -> None:
        # Backward pass: discounted return G_t for every step of the episode.
        returns = [0.0] * len(self._trajectory)
        g = 0.0
        for t in range(len(self._trajectory) - 1, -1, -1):
            g = self._trajectory[t][2] + self.gamma * g
            returns[t] = g

        # Forward pass: first-visit update of Q towards the observed return.
        seen: set[tuple[int, int]] = set()
        for t, (state, action, _reward) in enumerate(self._trajectory):
            if (state, action) in seen:
                continue
            seen.add((state, action))
            self.q_table[state, action] += self.alpha * (
                returns[t] - self.q_table[state, action]
            )

        self._trajectory.clear()
