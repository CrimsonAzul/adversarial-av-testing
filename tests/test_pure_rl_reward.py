"""The pure-RL reward ranks behaviours as intended in the return PPO maximises (discounted, gamma 0.99), from a
beginner's position (LOG.md, 2026-11-12). rl1's reward failed this: braking until "stuck" (-11.1) beat every
beginner who drove (-13.5 and -20.6), and rl1 learned to brake. On these 6 scenes (2026-11-12), discounted:
rl1's reward     brake -11.1, beginners -15.6 / -21.8, creep +0.3, reckless -9.1, d17 +5.3 (the trap);
progress, -30    brake -11.5, beginners  -9.1 / -16.8 (the fast beginner still lost to braking);
progress, -10    brake -11.5, beginners  +1.6 /  -2.0, creep +5.6, reckless +44.0, d17 +71.8 (rl2).
rl2 then learned to stop once an event object came into view (LOG.md, 2026-11-12); the "shy" driver does that, and
progress_stall (rl3) makes each step of a stop with a clear path cost (test_standing_still_costs_only_...).
rl2 and rl3 never passed an obstacle; progress_pass (rl4) adds a hint towards the free lane (test_passing_hint_...).
Own module: one MetaDrive engine at a time."""
import numpy as np
import torch  # noqa: F401  (before MetaDrive)

from avtest import scenario as sc, seeds
from avtest.drivers import SUTDriver
from avtest.pure_rl import STALL_COST, STALL_KMH, PureRLEnv
from avtest.tactical import TacticalController

GAMMA = 0.99
# the imitation driver d17 these tests drive and vary; it was models/sut.zip until attempt 4 froze rl10 (LOG.md, 2026-11-28)
D17 = "runs/driver/d17/model_best_bc.zip"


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


def event_gap(env) -> float:
    """Metres along the route from the ego to the event object (an obstacle's warning triangle, else the event
    vehicle), in any lane; inf when there is none."""
    em = env.engine.managers["event_manager"]
    if em.npc is None or em.ego_path is None:
        return float("inf")
    target = em.s - 8.0 if em.values["event"] == "obstacle" else em.s
    return float(target - em.ego_path.project(env.agent.position))


class D17Steering:
    """d17's steering with another speed policy: "creep" holds 3 km/h (avoids "stuck", runs into the timeout);
    "reckless" keeps full throttle (ignores traffic and events); "blind" holds 30 km/h (rl2's typical top speed) and
    ignores events; "shy" is "blind" until the event object, in any lane, is within 50 m along the route, then
    brakes and stays stopped (rl2's stuck behaviour)."""
    def __init__(self, d17, mode): self.d17, self.mode = d17, mode
    def start(self, env): self.d17.start(env); self.stopped = False
    def act(self, env, obs):
        a = np.array(self.d17.act(env, obs), np.float32)
        speed = env.agent.speed_km_h
        if self.mode == "reckless":
            a[1] = 1.0
        elif self.mode == "creep":
            a[1] = 0.3 if speed < 3.0 else -0.2
        else:
            self.stopped = self.stopped or (self.mode == "shy" and event_gap(env) < 50.0)
            a[1] = -1.0 if self.stopped else float(np.clip(0.1 * (30.0 - speed), -1.0, 1.0))
        return a


def returns(reward: str, scenes: int = 6, difficulty: float = 0.3) -> dict:
    """{driver: (mean discounted return, mean total return, outcomes)} on the same training scenes, at the
    curriculum's starting difficulty, where PPO starts from random weights."""
    env = PureRLEnv(("T1", "T2", "T3"), None, seed=11, reward=reward)
    env.set_difficulty(difficulty)
    d17 = SUTDriver(D17)
    drivers = {"brake": Brake(), "beginner_slow": Beginner(0.3), "beginner_fast": Beginner(1.0),
               "creep": D17Steering(d17, "creep"), "shy": D17Steering(d17, "shy"),
               "blind": D17Steering(d17, "blind"), "reckless": D17Steering(d17, "reckless"), "d17": d17}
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


def test_progress_go_reward_makes_driving_pay_for_a_beginner_and_keeps_careful_driving_best():
    r = returns("progress_go")
    disc = {k: v[0] for k, v in r.items()}
    total = {k: v[1] for k, v in r.items()}
    # a beginner gains by driving rather than braking (rl1's reward: the opposite)
    assert disc["beginner_slow"] > disc["brake"] and disc["beginner_fast"] > disc["brake"], r
    # stopping for an event object that is not in the way is worse than driving on (rl2's stuck behaviour)
    assert disc["shy"] < disc["blind"], r
    # careful, complete driving is still the best behaviour, discounted and in total
    assert all(disc["d17"] > v for k, v in disc.items() if k != "d17"), r
    assert all(total["d17"] > v for k, v in total.items() if k != "d17"), r
    # careful > reckless > frozen in total reward (LOG.md, 2026-11-01)
    assert total["d17"] > total["reckless"] > total["brake"], r


def obstacle_ahead_scene() -> sc.Scenario:
    """T1, three straight blocks, two lanes, no traffic; a broken-down car in the ego's lane, its warning
    triangle about 56 m ahead of the ego's start."""
    names = [p.name for p in sc.PARAMS]
    theta = np.full(len(names), 0.5)
    for name, x in {"block_1": 0.25, "block_2": 0.25, "block_3": 0.25, "lane_num": 0.25, "traffic_density": 0.0,
                    "event": 0.75, "event_lane": 0.1, "event_ahead": 0.2}.items():
        theta[names.index(name)] = x
    scene = sc.decode(theta, seeds.draw(np.random.default_rng(0), "train"), "T1")
    assert scene.values["map"] == "SSS" and scene.values["event"] == "obstacle"
    assert scene.values["event_lane"] == "same" and scene.values["traffic_density"] == 0.0
    return scene


def drive(env, scene, throttle=None, driver=None) -> tuple[list, list, str]:
    """(rewards, speeds in km/h, outcome) of one episode on ``scene``: steering straight with throttle(vehicle), or
    driven by ``driver``."""
    env.env.load(scene)
    obs, _ = env.env.reset()
    env.history.reset()
    env.steer, env.steer_change, env.steps, env.passing = 0.0, 0.0, 0, None
    if driver is not None:
        driver.start(env.env)
    rewards, speeds = [], []
    while True:
        action = driver.act(env.env, obs[:813]) if driver is not None else [0.0, throttle(env.env.agent)]
        obs, r, term, trunc, info = env.step(np.array(action, np.float32))
        rewards.append(r)
        speeds.append(env.env.agent.speed_km_h)
        if term or trunc:
            return rewards, speeds, info["outcome"]


def test_standing_still_costs_only_when_the_path_is_clear():
    """Braking from the start, with the obstacle far ahead, costs STALL_COST every step; driving up to it and
    waiting behind it costs nothing while waiting. Both end "stuck" (-30)."""
    env = PureRLEnv(reward="progress_stall")
    scene = obstacle_ahead_scene()
    try:
        rewards, speeds, outcome = drive(env, scene, lambda ego: -1.0)
        assert outcome == "stuck"
        assert np.allclose(rewards[:-1], -STALL_COST, atol=0.02), rewards[:5]          # the car settles at spawn
        assert rewards[-1] == -30.0

        waiter = lambda ego: -1.0 if TacticalController.time_to_collision(ego, 40.0)[1] < 12.0 else 0.3
        rewards, speeds, outcome = drive(env, scene, waiter)
        assert outcome == "stuck" and max(speeds) > 15.0
        moved = int(np.argmax(np.array(speeds) > 5.0))
        waiting = [r for r, v in zip(rewards[moved:-1], speeds[moved:-1]) if v < STALL_KMH]
        assert len(waiting) > 50 and all(r > -STALL_COST / 2 for r in waiting), waiting[:5]      # no stall cost
        assert rewards[-1] == -30.0
    finally:
        env.close()


def test_passing_hint_pays_for_moving_to_the_free_lane_and_nothing_for_waiting():
    """On a straight road with a broken-down car in the ego's lane, d17 changes lane and passes: progress_pass pays
    it a few points more than progress_stall (3 per metre sideways until it is in the free lane). Waiting behind
    the triangle without moving sideways earns no hint."""
    scene = obstacle_ahead_scene()
    waiter = lambda ego: -1.0 if TacticalController.time_to_collision(ego, 40.0)[1] < 12.0 else 0.3
    totals = {}
    for reward in ("progress_stall", "progress_pass"):
        env = PureRLEnv(reward=reward)
        try:
            rewards, _, outcome = drive(env, scene, driver=SUTDriver(D17))
            assert outcome == "success"
            waited, _, stuck = drive(env, scene, waiter)
            assert stuck == "stuck"
            totals[reward] = (float(np.sum(rewards)), float(np.sum(waited)))
        finally:
            env.close()
    hint = totals["progress_pass"][0] - totals["progress_stall"][0]
    assert 2.0 < hint < 8.0, totals
    assert abs(totals["progress_pass"][1] - totals["progress_stall"][1]) < 0.5, totals


def test_holding_the_brake_on_a_clear_path_costs_more_than_releasing_it():
    """progress_go: standing still with a clear path costs STALL_COST per step with the brake released and twice
    that with it fully applied, so releasing the brake pays at once (rl4 stood still with the brake held)."""
    env = PureRLEnv(reward="progress_go")
    scene = obstacle_ahead_scene()
    try:
        held, _, outcome = drive(env, scene, lambda ego: -1.0)
        released, _, _ = drive(env, scene, lambda ego: 0.0)
        half, _, _ = drive(env, scene, lambda ego: -0.5)
        assert outcome == "stuck"
        assert np.allclose(held[:-1], -2 * STALL_COST, atol=0.02), held[:5]
        assert np.allclose(released[:-1], -STALL_COST, atol=0.02), released[:5]
        assert np.allclose(half[:-1], -1.5 * STALL_COST, atol=0.02), half[:5]
    finally:
        env.close()


def test_cornering_cost_charges_only_lateral_acceleration_above_a0_on_curves():
    """progress_corner: CORNER_COST per m/s² of speed² / radius above CORNER_A0 on a curved lane, nothing on a
    straight one (LOG.md, 2026-11-26)."""
    from types import SimpleNamespace
    from metadrive.component.lane.circular_lane import CircularLane
    from avtest.pure_rl import CORNER_A0, CORNER_COST, corner_cost
    curve = CircularLane.__new__(CircularLane)
    curve.radius = 30.0
    car = lambda kmh, lane=curve: SimpleNamespace(lane=lane, speed_km_h=kmh)
    assert (CORNER_A0, CORNER_COST) == (5.0, 0.1)
    assert corner_cost(car(44.0)) == 0.0                                        # 4.98 m/s²
    assert abs(corner_cost(car(50.0)) - 0.1 * ((50 / 3.6) ** 2 / 30 - 5)) < 1e-9 and 0.14 < corner_cost(car(50.0)) < 0.15
    curve.radius = 27.0
    assert 1.1 < corner_cost(car(75.0)) < 1.11                                  # 16.1 m/s²
    assert corner_cost(car(120.0, lane=SimpleNamespace(radius=27.0))) == 0.0     # not a curved lane


def test_progress_corner_is_progress_go_minus_the_cornering_cost():
    """On three curves at d17's steering and full throttle, progress_corner pays exactly progress_go minus
    corner_cost at every step, and charges something."""
    from avtest.pure_rl import corner_cost
    names = [p.name for p in sc.PARAMS]
    theta = np.full(len(names), 0.5)
    for name, x in {"block_1": 0.75, "block_2": 0.75, "block_3": 0.75, "traffic_density": 0.0,
                    "event": 0.75, "event_ahead": 1.0, "event_lane": 0.9}.items():
        theta[names.index(name)] = x
    scene = sc.decode(theta, seeds.draw(np.random.default_rng(0), "train"), "T1")
    assert scene.values["map"] == "CCC"
    d17 = SUTDriver(D17)
    runs = {}
    for reward in ("progress_go", "progress_corner"):
        env = PureRLEnv(reward=reward)
        costs = []
        try:
            reckless = D17Steering(d17, "reckless")
            env.env.load(scene)
            obs, _ = env.env.reset()
            env.history.reset()
            env.steer, env.steer_change, env.steps, env.passing = 0.0, 0.0, 0, None
            reckless.start(env.env)
            rewards = []
            while True:
                obs, r, term, trunc, info = env.step(reckless.act(env.env, obs[:813]))
                rewards.append(r)
                costs.append(0.0 if term or trunc else corner_cost(env.env.agent))
                if term or trunc:
                    break
        finally:
            env.close()
        runs[reward] = (np.array(rewards), np.array(costs))
    go, corner = runs["progress_go"][0], runs["progress_corner"][0]
    assert len(go) == len(corner)
    assert np.allclose(go - corner, runs["progress_corner"][1], atol=1e-5)
    assert runs["progress_corner"][1].sum() > 1.0, runs["progress_corner"][1].sum()
