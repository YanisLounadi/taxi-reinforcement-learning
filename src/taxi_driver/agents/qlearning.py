from __future__ import annotations

import numpy as np

from taxi_driver.agents.tabular import TabularAgent


class QLearningAgent(TabularAgent, name="qlearning"):
    """Q-Learning (off-policy TD control) agent."""

    def _update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        **kwargs,
    ) -> None:
        td_target = reward + self.gamma * np.max(self.q_table[next_state]) * (
            1 - terminated
        )
        self.q_table[state, action] += self.alpha * (
            td_target - self.q_table[state, action]
        )
