"""Pure reinforcement learning of an end-to-end driver (author's decision, LOG.md 2026-11-11): PPO from random
weights, by trial and error, with no teacher and no imitation.

The network sees what d17 sees, the 813 sensor values with the lane model and their change over the last 0.2 s
(avtest.policy.FrameHistory), and its two outputs, steering and throttle/brake, go to MetaDrive unchanged; from
rl4 the steering moves at most ``steer_rate`` per step (avtest.policy.slew), in training and in the driver file.

Rewards (``reward``); all give +20 for arriving and -30 for being stuck or timing out:
- ``"progress_corner"`` (rl10): ``"progress_go"`` minus a cornering cost on curved lanes, CORNER_COST per m/s² that
  the lateral acceleration (speed² / lane radius) exceeds CORNER_A0, per step (``corner_cost``). rl9ft left the
  road on 25-31 m curves taken at 7.9-18.3 m/s². On the curves of 100 T1 scenes it completed, it peaked at
  5.9 m/s² (median) and 8.5 (95th percentile). The cost would charge it 2.6 per episode on average, under 1% of
  its return, against 1 off-road penalty in about 67 scenes (LOG.md, 2026-11-26). The driver sees the lane 40 m
  ahead (the lane model) and chooses its curve speeds itself: no limit is imposed.
- ``"progress_go"`` (from rl5): ``"progress_pass"`` with a standstill cost that grows with brake pressure:
  0.3 per step with the brake released, up to 0.6 with it fully applied. Every run so far ended many episodes
  standing still with a clear path and the brake held (rl4: 21 of 116 traffic-lesson replays, with and without
  action noise). With a flat cost, braking a little less changes nothing, so PPO gets no direction out of the
  stop; here every bit of brake released pays at once, until the car rolls and progress pays.
- ``"progress_pass"`` (rl4): ``"progress_stall"`` plus a hint for passing a blocked lane. While a stopped
  vehicle or object blocks the ego's lane within 60 m along the route and a neighbouring lane is free
  (``free_lane``), every metre moved sideways towards that lane pays 3 points (PASS_POINTS_PER_M) and every metre
  moved back costs 3, so dithering earns nothing and a completed change earns about 5. rl2 and rl3 never passed an
  obstacle: 0 of 49 obstacle scenes each, with and without action noise (LOG.md, 2026-11-12). A lane change is a
  few seconds of consistent steering through a stretch where the lane-centring factor pays nothing, which random
  exploration did not find. With this reward a timeout also ends the episode as a failure for PPO (earlier runs
  let PPO add the value of the state after the time limit, which softens the -30).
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

Architecture from rl6 (``controller``): the network decides and a controller steers. Its two outputs are a lane
command (left / keep / right of the current lane) and throttle/brake, and avtest.tactical.TacticalController turns
them into steering and throttle, as for the imitation drivers d8-d13 (LOG.md, 2026-11-01: steering copied by a
network weaved off the road; with the controller off-road fell from 40% to 0-1%). rl1-rl5 steered themselves and
never got past steering: their policies commanded full lock left and right in alternation (LOG.md, 2026-11-14).

Lessons (``LESSONS``, from rl4; scripts.train_rl moves through them): "road" has no traffic and no event;
"traffic" adds the tier's traffic; "obstacle_beside" a broken-down car in another lane; "obstacle_ahead" one in the
ego's lane; "lead_brake" and "cut_in" those events; "full" is the scene distribution of validation and
qualification. An episode of a lesson is a scene of that kind with every other parameter drawn as usual, at full
difficulty; LESSON_REVIEW of the episodes come from earlier lessons, so earlier skills stay trained.

``PureRLEnv`` is the training environment; the trained network is saved as an avtest.policy.PureRLModel file, which
drives like any SUT (scripts.qualify, scripts.run_search, scripts.watch_driver).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from . import scenario as sc, seeds
from .policy import LANE_CHOICES, THROTTLE_BINS, FrameHistory, discrete_action, slew
from .sim import E2E_OBS_DIM, FAILURE_PENALTY, STUCK_WINDOW, AVTestEnv, sensor_config

REWARDS = ("progress_corner", "progress_go", "progress_pass", "progress_stall", "progress", "rl1")
GO_REWARDS = ("progress_corner", "progress_go")                     # the standstill cost grows with brake pressure
PASS_REWARDS = GO_REWARDS + ("progress_pass",)                      # passing hint; a timeout ends as a failure
PROGRESS_POINTS_PER_M = 1.0
PROGRESS_CAP_KMH = 60.0       # the road's cruise speed (the 60 km/h SUT and references)
CRASH_PENALTY = 10.0          # collision or off-road; stuck and timeout keep sim.FAILURE_PENALTY (30)
STALL_KMH = 2.0               # standing still
STALL_CLEAR_M = 25.0          # nothing in the ego's path within this bumper gap along its route
STALL_COST = FAILURE_PENALTY / STUCK_WINDOW     # 0.3 per step: the stuck penalty, paid while the stop lasts
PASS_AHEAD_M = 60.0           # a stopped vehicle or object this near in the ego's lane blocks it
PASS_POINTS_PER_M = 3.0       # per metre sideways towards the free lane; a change across 3-4 m lanes earns 4.5-6
CORNER_A0 = 5.0               # m/s²: lateral acceleration on a curve that costs nothing
CORNER_COST = 0.1             # per m/s² above CORNER_A0, per step: 30 m curve at 50 km/h 0.14, at 44 km/h 0
LESSONS = ("road", "traffic", "obstacle_beside", "obstacle_ahead", "lead_brake", "cut_in", "full")
LESSON_REVIEW = 0.3           # share of episodes drawn from earlier lessons


def stall_cost(vehicle, brake: float = 0.0) -> float:
    """STALL_COST when the ego stands still with nothing in its path within STALL_CLEAR_M along its route, else 0.
    The path test is the emergency-braking layer's (tactical.TacticalController.time_to_collision): an object
    counts if it overlaps the ego's footprint, measured along the ego's route, so on a curve an object in the lane
    ahead counts and one in the next lane does not. ``brake`` (0 to 1, the brake pressure applied; reward
    "progress_go") raises the cost to STALL_COST * (1 + brake)."""
    if vehicle.speed_km_h >= STALL_KMH:
        return 0.0
    from .tactical import TacticalController
    clear = TacticalController.time_to_collision(vehicle, STALL_CLEAR_M)[1] == float("inf")
    return STALL_COST * (1.0 + float(np.clip(brake, 0.0, 1.0))) if clear else 0.0


def corner_cost(vehicle) -> float:
    """progress_corner: CORNER_COST per m/s² that the ego's lateral acceleration on its lane's curve, speed² /
    radius, exceeds CORNER_A0; 0 on a straight lane."""
    from metadrive.component.lane.circular_lane import CircularLane
    lane = vehicle.lane
    if not isinstance(lane, CircularLane):
        return 0.0
    return CORNER_COST * max(0.0, (vehicle.speed_km_h / 3.6) ** 2 / lane.radius - CORNER_A0)


def free_lane(vehicle):
    """The neighbouring lane to move to, or None: a lane of the ego's road and direction that is free of stopped
    vehicles and static objects for PASS_AHEAD_M along the route, while such an object blocks the ego's own lane
    within that distance (tactical.TacticalController.stopped_object_ahead, the imitation teacher's lane guard:
    objects the ego's lidar detects, placed by lane along the route). The left neighbour is tried first."""
    from .tactical import TacticalController
    lanes, lane = vehicle.navigation.current_ref_lanes, vehicle.lane
    if lanes is None or lane not in lanes:
        return None
    if TacticalController.stopped_object_ahead(vehicle, lane, PASS_AHEAD_M) == float("inf"):
        return None
    here = lanes.index(lane)
    for k in (here - 1, here + 1):
        if 0 <= k < len(lanes) and \
                TacticalController.stopped_object_ahead(vehicle, lanes[k], PASS_AHEAD_M) == float("inf"):
            return lanes[k]
    return None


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


def lesson_scene(rng: np.random.Generator, lesson: str, tiers: tuple, weights) -> tuple:
    """(scene, whether its event runs, tier) for one episode of ``lesson``: a train-split scene with θ drawn
    uniformly, then made a scene of the lesson's kind (module docstring). The cut-in lesson uses the tiers that
    have cut-ins; if none of ``tiers`` has, its scenes are the tier's own."""
    names = [p.name for p in sc.PARAMS]
    tier = tiers[int(rng.choice(len(tiers), p=weights))]
    theta = np.array(sc.sample(rng, 1)[0], dtype=float)
    events = lesson not in ("road", "traffic")
    if lesson == "road":
        theta[names.index("traffic_density")] = 0.0
    elif lesson in ("obstacle_beside", "obstacle_ahead"):
        theta = sc.with_event(theta, "obstacle", tier)
        lane = sc.EVENT_LANES.index("same") if lesson == "obstacle_ahead" else \
            int(rng.choice([k for k, name in enumerate(sc.EVENT_LANES) if name != "same"]))
        theta[names.index("event_lane")] = (lane + 0.5) / len(sc.EVENT_LANES)
    elif lesson == "lead_brake":
        theta = sc.with_event(theta, "lead_brake", tier)
    elif lesson == "cut_in":
        with_cut_in = [t for t in tiers if "cut_in" in sc.TIERS[t]["events"]]
        if with_cut_in:
            if tier not in with_cut_in:
                tier = with_cut_in[int(rng.integers(len(with_cut_in)))]
            theta = sc.with_event(theta, "cut_in", tier)
    elif lesson != "full" and lesson != "traffic":
        raise ValueError(f"unknown lesson {lesson}")
    return sc.decode(theta, seeds.draw(rng, "train"), tier), events, tier


class PureRLEnv(gym.Env):
    """One training environment: every reset draws a tier from ``tiers`` (with ``weights``), θ uniformly (made
    easier by ``set_difficulty``) and a train-split map seed. Actions are MetaDrive's (steering, throttle/brake) in
    [-1, 1], applied unchanged, or with the steering moved at most ``steer_rate`` per step (None: no limit).
    Observations: the 813 sensor values and their change over 0.2 s (1,626 values). ``reward``: one of REWARDS
    (module docstring). At an episode's end ``info`` also has the scene's event and the mean change of the applied
    steering per step, for the training log."""

    def __init__(self, tiers: tuple = ("T1", "T2", "T3"), weights: tuple | None = None, seed: int = 0,
                 reward: str = "progress_go", steer_rate: float | None = None, controller: dict | None = None,
                 discrete: bool = False):
        super().__init__()
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}")
        self.tiers, self.reward, self.steer_rate = tuple(tiers), reward, steer_rate
        self.controller = None          # TacticalController settings: actions are then (lane command, throttle)
        if controller is not None:
            from .tactical import TacticalController
            self.controller = TacticalController(**controller)
        self.weights = np.full(len(self.tiers), 1 / len(self.tiers)) if weights is None else \
            np.asarray(weights, dtype=float) / np.sum(weights)
        self.rng, self.difficulty = np.random.default_rng(seed), 1.0
        self.lesson, self.episode_lesson = None, None
        config = sensor_config(E2E_OBS_DIM)
        if reward != "rl1":            # MetaDrive's step reward becomes metres of progress x lane centring
            config.update(driving_reward=PROGRESS_POINTS_PER_M, speed_reward=0.0,
                          out_of_road_penalty=CRASH_PENALTY, crash_vehicle_penalty=CRASH_PENALTY,
                          crash_object_penalty=CRASH_PENALTY, crash_sidewalk_penalty=CRASH_PENALTY)
        self.env = AVTestEnv(config)
        self.history = FrameHistory()
        low = np.concatenate([np.zeros(E2E_OBS_DIM), -np.ones(E2E_OBS_DIM)]).astype(np.float32)
        self.observation_space = gym.spaces.Box(low, np.ones(2 * E2E_OBS_DIM, dtype=np.float32), dtype=np.float32)
        self.discrete = bool(discrete)          # rl9 on: (lane choice, throttle level), for the controller
        if self.discrete and controller is None:
            raise ValueError("discrete actions are lane choices: they need a controller")
        self.action_space = gym.spaces.MultiDiscrete([len(LANE_CHOICES), len(THROTTLE_BINS)]) if self.discrete else \
            gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.last_outcome = None

    def set_difficulty(self, d: float):
        self.difficulty = float(d)

    def set_lesson(self, lesson: str | None):
        """The lesson the next episodes are drawn from (one of LESSONS); None: rl1-rl3's scenes, every kind from the
        first step, made easier by ``set_difficulty``."""
        if lesson is not None and lesson not in LESSONS:
            raise ValueError(f"lesson must be one of {LESSONS}")
        self.lesson = lesson

    def reset(self, *, seed=None, options=None):
        if self.lesson is None:
            tier = self.tiers[int(self.rng.choice(len(self.tiers), p=self.weights))]
            theta = curriculum_theta(sc.sample(self.rng, 1)[0], self.difficulty)
            scene, events, self.episode_lesson = sc.decode(theta, seeds.draw(self.rng, "train"), tier), True, None
        else:
            reached = LESSONS.index(self.lesson)
            review = reached > 0 and self.rng.random() < LESSON_REVIEW
            self.episode_lesson = LESSONS[int(self.rng.integers(reached))] if review else self.lesson
            scene, events, tier = lesson_scene(self.rng, self.episode_lesson, self.tiers, self.weights)
        self.env.events = events
        self.env.load(scene)
        obs, info = self.env.reset()
        self.history.reset()
        if self.controller is not None:
            self.controller.reset()
        self.steer, self.steer_change, self.steps, self.passing = 0.0, 0.0, 0, None
        return self.history(obs), {"tier": tier}

    def pass_hint(self) -> float:
        """PASS_POINTS_PER_M per metre moved sideways towards the free lane since the last step (negative when
        moving away); 0 when no lane is blocked, or on the first step with a new free lane."""
        ego = self.env.agent
        target = free_lane(ego)
        if target is None:
            self.passing = None
            return 0.0
        distance = abs(float(target.local_coordinates(ego.position)[1]))
        gain = PASS_POINTS_PER_M * (self.passing[1] - distance) \
            if self.passing is not None and self.passing[0] is target else 0.0
        self.passing = (target, distance)
        return gain

    def step(self, action):
        if self.discrete:
            action = discrete_action(action)
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        if self.controller is not None:
            action = np.asarray(self.controller.low_level(self.env.agent, action), dtype=np.float32)
        steer = slew(self.steer, action[0], self.steer_rate)
        self.steer_change += abs(steer - self.steer)
        self.steer, self.steps, action[0] = steer, self.steps + 1, steer
        obs, reward, terminated, truncated, info = self.env.step(action)
        keep = {k: v for k, v in info.items() if k in ("outcome", "route_completion")}
        if terminated or truncated:
            self.last_outcome = info["outcome"]
            keep.update(event=self.env.scenario.values["event"] if self.env.events else "none",
                        lesson=self.episode_lesson, steer_change=self.steer_change / self.steps)
            if self.reward in PASS_REWARDS:                         # a timeout is a failure, not a cut-off
                terminated, truncated = True, False
        elif self.reward != "rl1":
            speed = self.env.agent.speed_km_h
            if speed > PROGRESS_CAP_KMH:
                reward *= PROGRESS_CAP_KMH / speed
            if self.reward != "progress":
                reward -= stall_cost(self.env.agent, -float(action[1]) if self.reward in GO_REWARDS else 0.0)
            if self.reward in PASS_REWARDS:
                reward += self.pass_hint()
            if self.reward == "progress_corner":
                reward -= corner_cost(self.env.agent)
        return self.history(obs), reward, terminated, truncated, keep

    def close(self):
        self.env.close()


def env_fn(tiers: tuple, weights: tuple | None, seed: int, reward: str = "progress_go",
           steer_rate: float | None = None, controller: dict | None = None, discrete: bool = False):
    def make():
        import torch  # noqa: F401  (before MetaDrive)
        return PureRLEnv(tiers, weights, seed, reward, steer_rate, controller, discrete)
    return make
