"""The pure-RL training environment on a real simulator (own module: one MetaDrive engine at a time)."""
import numpy as np

import torch  # noqa: F401  (before MetaDrive)
from avtest.pure_rl import PureRLEnv


def test_actions_go_to_the_car_unchanged_and_observations_are_what_d17_sees():
    env = PureRLEnv(("T1",), None, seed=4)
    try:
        obs, info = env.reset()
        assert info["tier"] == "T1" and obs.shape == (2 * 813,) and env.observation_space.contains(obs)
        assert np.all(obs[813:] == 0)                                     # no change yet at the episode's start
        actions = [np.array([0.2, 0.5]), np.array([-0.4, 1.7]), np.array([0.0, -0.3])]
        for action in actions:
            obs, reward, term, trunc, info = env.step(action)
            applied = env.env.agent.last_current_action[-1]
            assert np.allclose(applied, np.clip(action, -1, 1), atol=1e-6)   # no controller in between
            assert obs.shape == (2 * 813,) and np.all(obs[:813] >= 0) and np.all(obs[:813] <= 1)
        # the observation is FrameHistory's: the change over the last 2 steps
        env.reset()
        frames = []
        for action in actions:
            obs, *_ = env.step(action)
            frames.append(obs)
        assert np.allclose(frames[2][813:], frames[2][:813] - frames[0][:813], atol=1e-3)
        env.set_difficulty(0.3)
        env.reset()
        assert env.difficulty == 0.3
    finally:
        env.close()
