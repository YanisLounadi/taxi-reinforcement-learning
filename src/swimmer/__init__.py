"""Bonus task: deep RL agents on the MuJoCo Swimmer-v5 environment.

Swimmer has a *continuous* action space (Box(-1, 1, (2,))), so the classic DQN
from ``taxi_driver`` cannot be applied directly. Two agents live here:

- ``swimmer-dqn``: deep Q-learning over a *discretised* action grid (faithful to
  the "deep Q-learning" brief, reuses the taxi_driver infrastructure).
- ``swimmer-td3``: an actor-critic baseline built for continuous control, used as
  a comparison point.

The module reuses ``taxi_driver``'s BaseAgent registry, metrics, serialization
and plotting; it adds its own continuous env wrapper, networks and a video
checkpoint pipeline to visualise the agent learning to swim.
"""

from __future__ import annotations
