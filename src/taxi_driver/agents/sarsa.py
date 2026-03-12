from __future__ import annotations

from taxi_driver.agents.tabular import TabularAgent


class SarsaAgent(TabularAgent, name="sarsa"):
    """SARSA (on-policy TD control) agent."""

    def _update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        **kwargs,
    ) -> None:
        next_action = kwargs["next_action"]
        td_target = reward + self.gamma * self.q_table[next_state, next_action] * (
            1 - terminated
        )
        self.q_table[state, action] += self.alpha * (
            td_target - self.q_table[state, action]
        )
