"""Pure reinforcement learning of an end-to-end driver (author's decision, LOG.md 2026-11-11): PPO from random
weights, by trial and error, with no teacher and no imitation.

The network sees what d17 sees, the 813 sensor values with the lane model and their change over the last 0.2 s
(avtest.policy.FrameHistory), and its two outputs, steering and throttle/brake, go to MetaDrive unchanged.

Rewards (``reward``); all give +20 for arriving and -30 for being stuck or timing out:
- ``"progress_stall"`` (from rl3): ``"progress"`` plus a cost of 0.3 per step (STALL_COST, the stuck penalty
  spread over the 10 s stuck window) for standing still (< 2 km/h) while nothing is in the ego's path within 25 m
  along its route (tactical.TacticalController.time_to_collision). rl2 braked to a stop once an obstacle or event
  vehicle came into view, also when it was in another lane or far ahead: 43 of its 48 stuck replays (LOG.md,
  2026-11-12). Under "progress" that stop costs nothing until "stuck" ends the episode 10 s later; here every step
  of it costs. Waiting behind something in the path costs nothing extra, so ramming gains nothing.
- ``"progress"`` (rl2): 1 point per metre of progress along the route (scaled by lane centring), counted up
  to 60 km/h only, so speeding earns nothing; -10 for a collision or leaving the road. Moving pays from the first
  step and standing still is the worst outcome, so a beginner gains by driving. A crash still costs more than its
  10 points: it ends the episode, losing what the rest of the route would pay (MetaDrive's own PPO reward has the
  same balance: 1 per metre, -5 per crash). tests/test_pure_rl_reward.py checks the ranking. Risk to watch:
  d1 (1 per metre, -10 per crash, no speed cap) learned to drive fast and crash; here progress stops paying above
  60 km/h, and careful driving out-scores full-throttle driving in the test.
- ``"rl1"``: the evaluation environment's reward, made for fine-tuning drivers that already drive: 0.05 per metre,
  0.02 per step at full speed and -30 for every failure. From random weights it is a trap (LOG.md, 2026-11-12):
  under gamma 0.99, braking until "stuck" at 10 s (discounted -11) beats any beginner who drives and leaves the
  road within seconds (-13 to -21), and rl1 braked for 22M steps.

``PureRLEnv`` is the training environment; the trained network is saved as an avtest.policy.PureRLModel file, which
drives like any SUT (scripts.qualify, scripts.run_search, scripts.watch_driver).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from . import scenario as sc, seeds
from .policy import FrameHistory
from .sim import E2E_OBS_DIM, FAILURE_PENALTY, STUCK_WINDOW, AVTestEnv, sensor_config

REWARDS = ("progress_stall", "progress", "rl1")
PROGRESS_POINTS_PER_M = 1.0
PROGRESS_CAP_KMH = 60.0       # the road's cruise speed (the 60 km/h SUT and references)
CRASH_PENALTY = 10.0          # collision or off-road; stuck and timeout keep sim.FAILURE_PENALTY (30)
STALL_KMH = 2.0               # standing still
STALL_CLEAR_M = 25.0          # nothing in the ego's path within this bumper gap along its route
STALL_COST = FAILURE_PENALTY / STUCK_WINDOW     # 0.3 per step: the stuck penalty, paid while the stop lasts


def stall_cost(vehicle) -> float:
    """STALL_COST when the ego stands still with nothing in its path within STALL_CLEAR_M along its route, else 0.
    The path test is the emergency-braking layer's (tactical.TacticalController.time_to_collision): an object
    counts if it overlaps the ego's footprint, measured along the ego's route, so on a curve an object in the lane
    ahead counts and one in the next lane does not."""
    if vehicle.speed_km_h >= STALL_KMH:
        return 0.0
    from .tactical import TacticalController
    return STALL_COST if TacticalController.time_to_collision(vehicle, STALL_CLEAR_M)[1] == float("inf") else 0.0


def curriculum_theta(theta: np.ndarray, difficulty: float) -> np.ndarray:
    """θ made easier for difficulty < 1, as for the earlier PPO drivers (sim.TrainingEnv): less traffic, milder
    events, events farther ahead and not slower than the ego."""
    theta = np.array(theta, dtype=float)
    names = [p.name for p in sc.PARAMS]
    theta[names.index("traffic_density")] *= difficulty
    theta[names.index("event_intensity")] *= difficulty
    for easy_high in ("event_ahead", "event_rel_speed_mps"):
        i = names.index(easy_high)
        theta[i] = 1 - difficulty * (1 - theta[i])
    return theta


class PureRLEnv(gym.Env):
    """One training environment: every reset draws a tier from ``tiers`` (with ``weights``), θ uniformly (made
    easier by ``set_difficulty``) and a train-split map seed. Actions are MetaDrive's (steering, throttle/brake) in
    [-1, 1], applied unchanged. Observations: the 813 sensor values and their change over 0.2 s (1,626 values).
    ``reward``: one of REWARDS (module docstring)."""

    def __init__(self, tiers: tuple = ("T1", "T2", "T3"), weights: tuple | None = None, seed: int = 0,
                 reward: str = "progress_stall"):
        super().__init__()
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}")
        self.tiers, self.reward = tuple(tiers), reward
        self.weights = np.full(len(self.tiers), 1 / len(self.tiers)) if weights is None else \
            np.asarray(weights, dtype=float) / np.sum(weights)
        self.rng, self.difficulty = np.random.default_rng(seed), 1.0
        config = sensor_config(E2E_OBS_DIM)
        if reward != "rl1":            # MetaDrive's step reward becomes metres of progress x lane centring
            config.update(driving_reward=PROGRESS_POINTS_PER_M, speed_reward=0.0,
                          out_of_road_penalty=CRASH_PENALTY, crash_vehicle_penalty=CRASH_PENALTY,
                          crash_object_penalty=CRASH_PENALTY, crash_sidewalk_penalty=CRASH_PENALTY)
        self.env = AVTestEnv(config)
        self.history = FrameHistory()
        low = np.concatenate([np.zeros(E2E_OBS_DIM), -np.ones(E2E_OBS_DIM)]).astype(np.float32)
        self.observation_space = gym.spaces.Box(low, np.ones(2 * E2E_OBS_DIM, dtype=np.float32), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.last_outcome = None

    def set_difficulty(self, d: float):
        self.difficulty = float(d)

    def reset(self, *, seed=None, options=None):
        tier = self.tiers[int(self.rng.choice(len(self.tiers), p=self.weights))]
        theta = curriculum_theta(sc.sample(self.rng, 1)[0], self.difficulty)
        self.env.load(sc.decode(theta, seeds.draw(self.rng, "train"), tier))
        obs, info = self.env.reset()
        self.history.reset()
        return self.history(obs), {"tier": tier}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(np.clip(np.asarray(action, dtype=np.float32), -1, 1))
        if terminated or truncated:
            self.last_outcome = info["outcome"]
        elif self.reward != "rl1":
            speed = self.env.agent.speed_km_h
            if speed > PROGRESS_CAP_KMH:
                reward *= PROGRESS_CAP_KMH / speed
            if self.reward == "progress_stall":
                reward -= stall_cost(self.env.agent)
        return self.history(obs), reward, terminated, truncated, \
            {k: v for k, v in info.items() if k in ("outcome", "route_completion")}

    def close(self):
        self.env.close()


def env_fn(tiers: tuple, weights: tuple | None, seed: int, reward: str = "progress_stall"):
    def make():
        import torch  # noqa: F401  (before MetaDrive)
        return PureRLEnv(tiers, weights, seed, reward)
    return make
