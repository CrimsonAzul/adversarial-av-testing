"""The pure-RL reward ranks behaviours as intended in the return PPO maximises (discounted, gamma 0.99), from a
beginner's position (LOG.md, 2026-11-12). rl1's reward failed this: braking until "stuck" (-11.1) beat every
beginner who drove (-13.5 and -20.6), and rl1 learned to brake. On these 6 scenes (2026-11-12), discounted:
rl1's reward     brake -11.1, beginners -15.6 / -21.8, creep +0.3, reckless -9.1, d17 +5.3 (the trap);
progress, -30    brake -11.5, beginners  -9.1 / -16.8 (the fast beginner still lost to braking);
progress, -10    brake -11.5, beginners  +1.6 /  -2.0, creep +5.6, reckless +44.0, d17 +71.8 (adopted).
Own module: one MetaDrive engine at a time."""
import numpy as np
import torch  # noqa: F401  (before MetaDrive)

from avtest.drivers import SUTDriver
from avtest.pure_rl import PureRLEnv

GAMMA = 0.99


class Brake:
    def start(self, env): pass
    def act(self, env, obs): return np.array([0.0, -1.0], np.float32)


class Beginner:
    """Fixed throttle, random steering held for 1 s: a driver that has not learned to steer."""
    def __init__(self, throttle): self.throttle = throttle
    def start(self, env): self.rng, self.t, self.steer = np.random.default_rng(1), 0, 0.0
    def act(self, env, obs):
        if self.t % 10 == 0:
            self.steer = float(self.rng.uniform(-0.3, 0.3))
        self.t += 1
        return np.array([self.steer, self.throttle], np.float32)


class D17Steering:
    """d17's steering with another speed policy: "creep" holds 3 km/h (avoids "stuck", runs into the timeout);
    "reckless" keeps full throttle (ignores traffic and events)."""
    def __init__(self, d17, mode): self.d17, self.mode = d17, mode
    def start(self, env): self.d17.start(env)
    def act(self, env, obs):
        a = np.array(self.d17.act(env, obs), np.float32)
        a[1] = 1.0 if self.mode == "reckless" else (0.3 if env.agent.speed_km_h < 3.0 else -0.2)
        return a


def returns(reward: str, scenes: int = 6, difficulty: float = 0.3) -> dict:
    """{driver: (mean discounted return, mean total return, outcomes)} on the same training scenes, at the
    curriculum's starting difficulty, where PPO starts from random weights."""
    env = PureRLEnv(("T1", "T2", "T3"), None, seed=11, reward=reward)
    env.set_difficulty(difficulty)
    d17 = SUTDriver("models/sut.zip")
    drivers = {"brake": Brake(), "beginner_slow": Beginner(0.3), "beginner_fast": Beginner(1.0),
               "creep": D17Steering(d17, "creep"), "reckless": D17Steering(d17, "reckless"), "d17": d17}
    out = {}
    try:
        for name, driver in drivers.items():
            env.rng = np.random.default_rng(11)               # the same scenes for every driver
            disc, total, outcomes = [], [], []
            for _ in range(scenes):
                obs, _ = env.reset()
                driver.start(env.env)
                rewards = []
                while True:
                    obs, r, term, trunc, info = env.step(driver.act(env.env, obs[:813]))
                    rewards.append(r)
                    if term or trunc:
                        break
                rw = np.array(rewards)
                disc.append(float(np.sum(rw * GAMMA ** np.arange(len(rw)))))
                total.append(float(rw.sum()))
                outcomes.append(info["outcome"])
            out[name] = (float(np.mean(disc)), float(np.mean(total)), outcomes)
    finally:
        env.close()
    return out


def test_progress_reward_makes_driving_pay_for_a_beginner_and_keeps_careful_driving_best():
    r = returns("progress")
    disc = {k: v[0] for k, v in r.items()}
    total = {k: v[1] for k, v in r.items()}
    # a beginner gains by driving rather than braking (rl1's reward: the opposite)
    assert disc["beginner_slow"] > disc["brake"] and disc["beginner_fast"] > disc["brake"], r
    # careful, complete driving is still the best behaviour, discounted and in total
    assert all(disc["d17"] > v for k, v in disc.items() if k != "d17"), r
    assert all(total["d17"] > v for k, v in total.items() if k != "d17"), r
    # careful > reckless > frozen in total reward (LOG.md, 2026-11-01)
    assert total["d17"] > total["reckless"] > total["brake"], r
