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


def test_steering_rate_limit_and_episode_info():
    """With a steering rate limit the car's steering moves at most that far per step towards the action; the
    episode's last info names the scene's event and the mean steering change, and (reward progress_pass) an
    episode never ends as a time-limit cut-off for PPO."""
    env = PureRLEnv(("T1",), None, seed=4, steer_rate=0.1)
    try:
        env.reset()
        applied = []
        for action in ([0.25, 0.5], [0.25, 0.5], [0.25, 0.5], [-1.0, 0.5]):
            env.step(np.array(action))
            applied.append(env.env.agent.last_current_action[-1][0])
        assert np.allclose(applied, [0.1, 0.2, 0.25, 0.15], atol=1e-6)
        while True:                                                     # brake until "stuck"
            _, _, term, trunc, info = env.step(np.array([0.0, -1.0]))
            if term or trunc:
                break
        assert info["outcome"] == "stuck" and term and not trunc
        assert info["event"] in ("lead_brake", "obstacle") and 0.0 < info["steer_change"] <= 0.1
    finally:
        env.close()


def test_lessons_leave_out_the_event_and_traffic_and_name_themselves_in_the_episode_info():
    env = PureRLEnv(("T1",), None, seed=4)
    try:
        env.set_lesson("road")
        env.reset()
        em = env.env.engine.managers["event_manager"]
        assert env.episode_lesson == "road" and em.npc is None and em.warning is None
        assert env.env.config["traffic_density"] == 0.0
        while True:                                                     # brake until "stuck"
            _, _, term, trunc, info = env.step(np.array([0.0, -1.0]))
            if term or trunc:
                break
        assert info["lesson"] == "road" and info["event"] == "none" and info["outcome"] == "stuck"
        env.set_lesson("obstacle_ahead")
        for _ in range(30):                                             # 30% of episodes review an earlier lesson
            env.reset()
            if env.episode_lesson == "obstacle_ahead":
                break
        values = env.env.scenario.values
        assert env.episode_lesson == "obstacle_ahead" and env.env.engine.managers["event_manager"].npc is not None
        assert values["event"] == "obstacle" and values["event_lane"] == "same"
        env.set_lesson(None)                                            # rl1-rl3's scenes: each with its event
        env.reset()
        assert env.episode_lesson is None and env.env.engine.managers["event_manager"].npc is not None
    finally:
        env.close()


def test_with_a_controller_the_action_is_a_lane_command_and_the_controller_steers():
    """rl6's architecture: commanding a lane change moves the car one lane over and keeps it on the road, and
    "keep" with throttle holds the lane, whatever the policy's first output does from step to step."""
    from avtest.tactical import YIELD_CONTROLLER
    env = PureRLEnv(("T1",), None, seed=4, controller=YIELD_CONTROLLER)
    try:
        env.set_lesson("road")
        env.reset()
        lanes, info = [], {}
        for k in range(160):                       # keep, then one side for 4 s, then the other
            command = 0.0 if k < 40 else (1.0 if k < 80 else -1.0)
            _, _, term, trunc, info = env.step(np.array([command, 0.4]))
            lanes.append(env.env.agent.lane_index[2])
            if term or trunc:
                break
        assert len(set(lanes[:40])) == 1 and len(set(lanes)) >= 2, lanes
        assert info.get("outcome") in (None, "success"), info
    finally:
        env.close()


def test_with_other_side_a_command_towards_a_missing_lane_changes_to_the_lane_that_exists():
    """On a straight two-lane road the ego is in an edge lane: commanding the side with no lane moves it to the
    other lane with OTHER_SIDE_CONTROLLER, and keeps it in its lane with rl6's YIELD_CONTROLLER."""
    from avtest import scenario as sc, seeds
    from avtest.tactical import OTHER_SIDE_CONTROLLER, YIELD_CONTROLLER
    names = [p.name for p in sc.PARAMS]
    theta = np.full(len(names), 0.5)
    for name, x in {"block_1": 0.25, "block_2": 0.25, "block_3": 0.25, "lane_num": 0.25,
                    "traffic_density": 0.0}.items():
        theta[names.index(name)] = x
    scene = sc.decode(theta, seeds.draw(np.random.default_rng(0), "train"), "T1")
    lanes_seen = {}
    for name, settings in (("other_side", OTHER_SIDE_CONTROLLER), ("yield", YIELD_CONTROLLER)):
        env = PureRLEnv(("T1",), None, seed=4, controller=settings)
        try:
            env.env.events = False
            env.env.load(scene)
            env.env.reset()
            env.history.reset()
            env.controller.reset()
            env.steer, env.steer_change, env.steps, env.passing = 0.0, 0.0, 0, None     # as reset() sets them
            nav = env.env.agent.navigation
            start = nav.current_ref_lanes.index(nav.current_lane)
            assert len(nav.current_ref_lanes) == 2
            missing = 1.0 if start == 0 else -1.0       # +1 = left; lane 0 is the leftmost
            seen, command = [], missing
            for _ in range(60):          # command the missing side until the lane changes, then keep
                env.step(np.array([command, 0.4]))
                seen.append(nav.current_ref_lanes.index(nav.current_lane))
                if seen[-1] != start:
                    command = 0.0
            lanes_seen[name] = (start, seen[-1])
        finally:
            env.close()
    assert lanes_seen["other_side"][1] != lanes_seen["other_side"][0], lanes_seen
    assert lanes_seen["yield"][1] == lanes_seen["yield"][0], lanes_seen


def test_with_commit_change_a_held_command_makes_one_lane_change_and_no_swing_back():
    """rl7ft's off-road traces: in the leftmost lane a held "left" changed to the right lane (other_side), and the same
    held command then took the car back. With COMMIT_CONTROLLER the held command makes one change and the car stays
    in the new lane; with OTHER_SIDE_CONTROLLER it comes back."""
    from avtest import scenario as sc, seeds
    from avtest.tactical import COMMIT_CONTROLLER, OTHER_SIDE_CONTROLLER
    names = [p.name for p in sc.PARAMS]
    theta = np.full(len(names), 0.5)
    for name, x in {"block_1": 0.25, "block_2": 0.25, "block_3": 0.25, "lane_num": 0.25,
                    "traffic_density": 0.0}.items():
        theta[names.index(name)] = x
    scene = sc.decode(theta, seeds.draw(np.random.default_rng(0), "train"), "T1")
    changes = {}
    for name, settings in (("commit", COMMIT_CONTROLLER), ("other_side", OTHER_SIDE_CONTROLLER)):
        env = PureRLEnv(("T1",), None, seed=4, controller=settings)
        try:
            env.env.events = False
            env.env.load(scene)
            env.env.reset()
            env.history.reset()
            env.controller.reset()
            env.steer, env.steer_change, env.steps, env.passing = 0.0, 0.0, 0, None     # as reset() sets them
            nav = env.env.agent.navigation
            start = nav.current_ref_lanes.index(nav.current_lane)
            missing = 1.0 if start == 0 else -1.0       # +1 = left; lane 0 is the leftmost
            seen = []
            for _ in range(80):                         # the command towards the missing side, held for 8 s
                env.step(np.array([missing, 0.4]))
                seen.append(nav.current_ref_lanes.index(nav.current_lane))
            changes[name] = sum(a != b for a, b in zip(seen, seen[1:]))
            if name == "commit":
                assert seen[-1] != start, seen
        finally:
            env.close()
    assert changes["commit"] == 1 and changes["other_side"] >= 2, changes


def test_discrete_actions_choose_a_lane_and_a_throttle_level():
    """rl9's action space: (lane choice, throttle level). Keep with full throttle accelerates in the lane; choosing a
    side that exists changes lane. Discrete actions without a controller are refused."""
    import pytest
    from avtest import scenario as sc, seeds
    from avtest.policy import THROTTLE_BINS
    from avtest.tactical import OTHER_SIDE_CONTROLLER
    with pytest.raises(ValueError):
        PureRLEnv(("T1",), None, seed=4, discrete=True)
    names = [p.name for p in sc.PARAMS]
    theta = np.full(len(names), 0.5)
    for name, x in {"block_1": 0.25, "block_2": 0.25, "block_3": 0.25, "lane_num": 0.25,
                    "traffic_density": 0.0}.items():
        theta[names.index(name)] = x
    scene = sc.decode(theta, seeds.draw(np.random.default_rng(0), "train"), "T1")
    env = PureRLEnv(("T1",), None, seed=4, controller=OTHER_SIDE_CONTROLLER, discrete=True)
    try:
        assert list(env.action_space.nvec) == [3, len(THROTTLE_BINS)]
        env.env.events = False
        env.env.load(scene)
        env.env.reset()
        env.history.reset()
        env.controller.reset()
        env.steer, env.steer_change, env.steps, env.passing = 0.0, 0.0, 0, None     # as reset() sets them
        nav = env.env.agent.navigation
        start = nav.current_ref_lanes.index(nav.current_lane)
        for _ in range(30):                                          # keep, full throttle
            env.step(np.array([1, len(THROTTLE_BINS) - 1]))
        assert env.env.agent.speed_km_h > 15 and nav.current_ref_lanes.index(nav.current_lane) == start
        towards = 2 if start == 0 else 0                             # the side that exists: right from lane 0
        lanes = []
        for _ in range(50):
            env.step(np.array([towards, 6]))
            lanes.append(nav.current_ref_lanes.index(nav.current_lane))
        assert lanes[-1] != start, lanes
    finally:
        env.close()
