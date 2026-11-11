"""Pure-RL drivers (avtest.pure_rl, avtest.policy.PureRLModel): the driver file and the curriculum, without MetaDrive."""
import gymnasium as gym
import numpy as np
import pytest
import torch  # noqa: F401

from avtest import scenario as sc
from avtest.pure_rl import curriculum_theta


class Spaces(gym.Env):
    """The pure-RL observation and action spaces, to build a PPO policy without a simulator."""
    observation_space = gym.spaces.Box(-1.0, 1.0, (2 * 813,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(2 * 813, np.float32), {}

    def step(self, action):
        return np.zeros(2 * 813, np.float32), 0.0, True, False, {}


def tiny_driver(tmp_path, stamp):
    from stable_baselines3 import PPO
    from stable_baselines3.common.running_mean_std import RunningMeanStd
    from avtest.policy import PureRLModel
    from avtest.tactical import stamp_controller
    ppo = PPO("MlpPolicy", Spaces(), n_steps=64, batch_size=64, seed=0, device="cpu",
              policy_kwargs={"net_arch": [16]})
    rms = RunningMeanStd(shape=(2 * 813,))
    rng = np.random.default_rng(0)
    rms.update(rng.random((50, 2 * 813)))
    path = tmp_path / "rl.zip"
    PureRLModel.save(ppo, rms, 10.0, 1e-8, 813, path)
    stamp_controller(path, stamp)
    return ppo, rms, path


def test_pure_rl_driver_file_drives_like_the_trained_policy(tmp_path):
    """The file holds the PPO policy and its observation normalisation; loaded, it normalises the frame-history
    input exactly as VecNormalize did in training, acts deterministically within [-1, 1], resets its history per
    episode, and SUTDriver drives it as an end-to-end driver."""
    from avtest.drivers import SUTDriver
    from avtest.policy import FrameHistory, PureRLModel, load_policy
    from avtest.tactical import END_TO_END
    ppo, rms, path = tiny_driver(tmp_path, END_TO_END)
    model = load_policy(path)
    assert isinstance(model, PureRLModel) and model.observation_space.shape == (813,)
    assert np.allclose(model.mean, rms.mean) and np.allclose(model.var, rms.var)
    obs = [np.random.default_rng(k).random(813).astype(np.float32) for k in range(4)]
    history = FrameHistory()
    for o in obs:
        features = history(o)
        expected = np.clip((features - rms.mean) / np.sqrt(rms.var + 1e-8), -10, 10).astype(np.float32)
        want, _ = ppo.predict(expected, deterministic=True)
        got, _ = model.predict(o)
        assert np.allclose(got, np.clip(want, -1, 1), atol=1e-6) and np.all(np.abs(got) <= 1)
    driver = SUTDriver(path)
    assert driver.end_to_end and driver.controller is None and driver.obs_size == 813
    driver.start(None)
    first = [driver.act(None, o) for o in obs]
    driver.start(None)                                   # a new episode: the frame history starts again
    assert all(np.array_equal(a, driver.act(None, o)) for a, o in zip(first, obs))


def test_pure_rl_driver_refuses_a_controller(tmp_path):
    from avtest.drivers import SUTDriver
    from avtest.tactical import SUT_CONTROLLER
    _, _, path = tiny_driver(tmp_path, SUT_CONTROLLER)
    with pytest.raises(ValueError):
        SUTDriver(path)


def test_curriculum_makes_scenes_easier_and_leaves_full_difficulty_unchanged():
    theta = np.random.default_rng(3).random(sc.DIM)
    names = [p.name for p in sc.PARAMS]
    assert np.array_equal(curriculum_theta(theta, 1.0), theta)
    easy = curriculum_theta(theta, 0.3)
    for name in ("traffic_density", "event_intensity"):
        assert easy[names.index(name)] == pytest.approx(0.3 * theta[names.index(name)])
    for name in ("event_ahead", "event_rel_speed_mps"):
        assert easy[names.index(name)] >= theta[names.index(name)]
    others = [i for i, n in enumerate(names) if n not in ("traffic_density", "event_intensity", "event_ahead",
                                                           "event_rel_speed_mps")]
    assert np.array_equal(easy[others], theta[others])
