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


def test_pure_rl_driver_file_with_a_controller_drives_through_it(tmp_path):
    """From rl6 the file records the controller the policy was trained with; SUTDriver then sends the policy's
    (lane command, throttle) through that controller, and resets both at the start of an episode."""
    from avtest.drivers import SUTDriver
    from avtest.tactical import YIELD_CONTROLLER
    _, _, path = tiny_driver(tmp_path, YIELD_CONTROLLER)
    driver = SUTDriver(path)
    assert not driver.end_to_end and driver.controller is not None and driver.controller_settings == YIELD_CONTROLLER
    driver.model.history(np.zeros(813, np.float32))
    driver.start(None)
    assert driver.model.history.frames == []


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


def test_pure_rl_driver_file_applies_its_steering_rate_limit(tmp_path):
    """A driver file saved with a steering rate limit moves its steering at most that far per step, from 0 at the
    start of every episode, and leaves the throttle alone; a file without one (rl1-rl3) passes steering through."""
    from avtest.policy import PureRLModel, load_policy, slew
    from avtest.tactical import END_TO_END, stamp_controller
    assert slew(0.0, 0.5, 0.1) == pytest.approx(0.1) and slew(0.1, -1.0, 0.1) == pytest.approx(0.0)
    assert slew(0.3, 0.35, 0.1) == pytest.approx(0.35) and slew(0.3, -0.9, None) == pytest.approx(-0.9)
    assert slew(0.95, 3.0, 0.1) == pytest.approx(1.0)                 # the target is clipped to full lock first
    ppo, rms, unlimited = tiny_driver(tmp_path, END_TO_END)
    path = tmp_path / "limited.zip"
    PureRLModel.save(ppo, rms, 10.0, 1e-8, 813, path, steer_rate=0.1)
    stamp_controller(path, END_TO_END)
    assert load_policy(unlimited).steer_rate is None
    model = load_policy(path)
    assert model.steer_rate == 0.1

    class Scripted:                                  # a policy that asks for these steering targets
        def __init__(self, targets): self.targets = list(targets)
        def predict(self, x, deterministic=True): return np.array([self.targets.pop(0), 0.7], np.float32), None

    targets = [0.8, 0.8, -0.9, -0.9, -0.9, 0.05]
    obs = np.zeros(813, np.float32)
    for _ in range(2):                               # two episodes: the limit starts from 0 in each
        model.ppo = Scripted(targets)
        model.reset()
        applied = [model.predict(obs)[0] for _ in targets]
        assert np.allclose([a[0] for a in applied], [0.1, 0.2, 0.1, 0.0, -0.1, 0.0], atol=1e-6)
        assert all(a[1] == pytest.approx(0.7) for a in applied)


def test_each_lesson_draws_its_own_kind_of_scene():
    from avtest.pure_rl import LESSONS, lesson_scene
    rng = np.random.default_rng(0)
    tiers, weights = ("T1", "T2", "T3"), np.full(3, 1 / 3)
    for lesson in LESSONS:
        for _ in range(40):
            scene, events, tier = lesson_scene(rng, lesson, tiers, weights)
            v = scene.values
            assert scene.tier == tier and events == (lesson not in ("road", "traffic"))
            if lesson == "road":
                assert v["traffic_density"] == 0.0
            elif lesson == "obstacle_beside":
                assert v["event"] == "obstacle" and v["event_lane"] in ("left", "right")
            elif lesson == "obstacle_ahead":
                assert v["event"] == "obstacle" and v["event_lane"] == "same"
            elif lesson == "lead_brake":
                assert v["event"] == "lead_brake"
            elif lesson == "cut_in":
                assert v["event"] == "cut_in" and tier in ("T2", "T3")
    # T1 has no cut-in: trained on T1 alone, the cut-in lesson's scenes are T1's own
    scene, events, tier = lesson_scene(rng, "cut_in", ("T1",), np.ones(1))
    assert events and tier == "T1" and scene.values["event"] in ("lead_brake", "obstacle")
    with pytest.raises(ValueError):
        lesson_scene(rng, "parking", tiers, weights)


def test_lesson_gate_passes_on_the_success_share_of_the_current_lessons_last_episodes():
    from scripts.train_rl import LessonGate
    gate = LessonGate("road", {"road": 0.75, "traffic": 0.5}, window=4)
    assert gate.record("road", True) is None and gate.record("road", False) is None
    assert gate.record("traffic", True) is None             # a review episode of another lesson does not count
    assert gate.record("road", True) is None and gate.share == pytest.approx(2 / 3)
    assert gate.record("road", False) is None               # T F T F: 2 of 4, below the gate
    assert gate.record("road", True) is None                # F T F T
    assert gate.record("road", True) == "traffic"           # T F T T: 3 of 4
    assert gate.lesson == "traffic" and gate.share is None  # the next lesson starts with an empty window
    assert [gate.record("traffic", s) for s in (True, False, False, True)] == [None, None, None, "obstacle_beside"]
    assert gate.record("obstacle_beside", True) is None     # no gate for it here: it stays


def test_a_lessons_run_ends_by_itself_on_a_stalled_lesson_or_a_validation_plateau():
    from scripts.train_rl import DEFAULTS, stop_reason
    cfg = dict(DEFAULTS, lesson_patience=3, val_patience=2)
    rows = lambda vals: [{"val_all_success": v} for v in vals] + [{"steps": 1}]
    assert stop_reason(None, 99, [], cfg) is None                              # --curriculum steps: never
    assert stop_reason("road", 2, [], cfg) is None and "stalled" in stop_reason("road", 3, [], cfg)
    assert stop_reason("full", 50, [], cfg) is None                            # the last lesson cannot stall
    assert stop_reason("full", 50, rows([0.1, 0.2, 0.15]), cfg) is None        # the best is 1 validation old
    assert "plateau" in stop_reason("full", 50, rows([0.1, 0.2, 0.15, 0.2]), cfg)   # a tie is not an improvement
    assert stop_reason("full", 50, rows([0.1, 0.2, 0.15, 0.25]), cfg) is None


def test_a_lane_command_towards_a_missing_lane_turns_to_the_other_side():
    """other_side (rl7): "left" in the leftmost lane becomes "right", and the reverse; commands with a lane on their
    side, "keep", one-lane roads and the controller without the option are unchanged."""
    from types import SimpleNamespace
    from avtest.tactical import OTHER_SIDE_CONTROLLER, YIELD_CONTROLLER, TacticalController
    lanes = ["lane0", "lane1", "lane2"]                  # index 0 is the leftmost lane
    car = lambda current, refs=lanes: SimpleNamespace(navigation=SimpleNamespace(current_lane=current,
                                                                                current_ref_lanes=refs))
    ctl = TacticalController(**OTHER_SIDE_CONTROLLER)
    assert ctl.resolve_side(car("lane0"), 1.0) == -1.0 and ctl.resolve_side(car("lane2"), -0.8) == 0.8
    assert ctl.resolve_side(car("lane1"), 1.0) == 1.0 and ctl.resolve_side(car("lane1"), -1.0) == -1.0
    assert ctl.resolve_side(car("lane0"), -1.0) == -1.0 and ctl.resolve_side(car("lane0"), 0.2) == 0.2
    assert ctl.resolve_side(car("lane0", ["lane0"]), 1.0) == 1.0                  # no lane on either side
    assert ctl.resolve_side(car("elsewhere"), 1.0) == 1.0                         # off the route's lanes
    assert TacticalController(**YIELD_CONTROLLER).resolve_side(car("lane0"), 1.0) == 1.0


def test_init_copies_a_runs_weights_and_lesson_and_restarts_its_chunk_count(tmp_path):
    from scripts.train_rl import init_from
    from avtest.records import read_json, write_json
    source, out = tmp_path / "rl6", tmp_path / "rl7"
    source.mkdir()
    out.mkdir()
    (source / "model_last.zip").write_bytes(b"weights")
    (source / "vecnormalize_last.pkl").write_bytes(b"stats")
    write_json(source / "curriculum.json", {"lesson": "obstacle_ahead", "chunks": 5, "passed": [[1, "traffic"]]})
    init_from(source, out)
    assert (out / "model_last.zip").read_bytes() == b"weights"
    assert (out / "vecnormalize_last.pkl").read_bytes() == b"stats"
    assert read_json(out / "curriculum.json") == {"lesson": "obstacle_ahead", "chunks": 0,
                                                  "passed": [[1, "traffic"]], "init": "rl6", "init_model": "last"}
    with pytest.raises(SystemExit):
        init_from(source, out)                           # the new run already has a model


def test_init_from_a_runs_best_checkpoint_uses_its_weights_and_observation_statistics(tmp_path):
    """--init-model best (rl7ft): the new run starts from model_best.zip, and its observation normalisation is the
    one that checkpoint recorded, not the run's later statistics; the reward normalisation comes from the run."""
    import pickle
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from scripts.train_rl import init_from
    from avtest.records import read_json, write_json
    from avtest.tactical import OTHER_SIDE_CONTROLLER
    source, out = tmp_path / "rl7", tmp_path / "rl7ft"
    source.mkdir()
    out.mkdir()
    ppo, rms, best = tiny_driver(source, OTHER_SIDE_CONTROLLER)         # its recorded normalisation: rms
    best.rename(source / "model_best.zip")
    (source / "model_last.zip").write_bytes(b"later weights")
    later = VecNormalize(DummyVecEnv([Spaces]))
    later.obs_rms.mean[:] = 0.5                                          # the run's later statistics
    later.ret_rms.var = np.array(7.0)
    later.save(str(source / "vecnormalize_last.pkl"))
    write_json(source / "curriculum.json", {"lesson": "full", "chunks": 9, "passed": [[1, "traffic"]]})
    init_from(source, out, "best")
    assert (out / "model_last.zip").read_bytes() == (source / "model_best.zip").read_bytes()
    with open(out / "vecnormalize_last.pkl", "rb") as f:
        stats = pickle.load(f)
    assert np.allclose(stats.obs_rms.mean, rms.mean) and np.allclose(stats.obs_rms.var, rms.var)
    assert float(stats.ret_rms.var) == 7.0
    VecNormalize.load(str(out / "vecnormalize_last.pkl"), DummyVecEnv([Spaces]))      # loads as training does
    assert read_json(out / "curriculum.json")["init_model"] == "best"


def test_commit_change_holds_a_started_change_and_rearms_only_after_keep():
    """commit_change (rl8): a change keeps its direction until the ego is in the new lane, the opposite command
    cancels it, and after either the command must return to "keep" before another change starts."""
    from types import SimpleNamespace
    from avtest.tactical import COMMIT_CONTROLLER, KEEP, OTHER_SIDE_CONTROLLER, TacticalController
    lanes = ["lane0", "lane1", "lane2"]                  # index 0 is the leftmost lane
    nav = SimpleNamespace(current_lane="lane1", current_ref_lanes=lanes)
    car = SimpleNamespace(navigation=nav)
    ctl = TacticalController(**COMMIT_CONTROLLER)
    assert ctl.hold_change(car, 0.0) == 0.0
    assert ctl.hold_change(car, 0.8) == 0.8 and ctl.change == (1, 0)          # left from lane 1 to lane 0
    assert ctl.hold_change(car, 0.1) == 1.0                                   # command back near zero: held
    assert ctl.hold_change(car, 0.35) == 1.0
    nav.current_lane = "lane0"                                                # arrived
    assert ctl.hold_change(car, 0.8) == KEEP and ctl.change is None           # not re-armed: ignored
    assert ctl.hold_change(car, -0.9) == KEEP                                 # still not re-armed
    assert ctl.hold_change(car, 0.0) == KEEP and ctl.armed                    # "keep" re-arms
    assert ctl.hold_change(car, -0.9) == -0.9 and ctl.change == (-1, 1)       # right, back to lane 1
    assert ctl.hold_change(car, 0.9) == KEEP and ctl.change is None           # the opposite cancels
    assert ctl.hold_change(car, 0.9) == KEEP and not ctl.armed
    ctl.reset()
    assert ctl.change is None and ctl.armed
    plain = TacticalController(**OTHER_SIDE_CONTROLLER)                       # without the option: unchanged
    assert [plain.hold_change(car, c) for c in (0.8, 0.1, -0.9)] == [0.8, 0.1, -0.9]


def test_a_discrete_driver_file_turns_lane_choices_and_throttle_levels_into_controller_commands(tmp_path):
    """rl9: the policy outputs (lane choice, throttle level); the driver file records the levels and hands the
    controller (lane command, throttle): left = +1, keep = 0, right = -1."""
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.running_mean_std import RunningMeanStd
    from avtest.drivers import SUTDriver
    from avtest.policy import LANE_CHOICES, THROTTLE_BINS, PureRLModel, discrete_action, load_policy
    from avtest.tactical import OTHER_SIDE_CONTROLLER, stamp_controller
    assert np.allclose(discrete_action([0, 8]), [1.0, 1.0]) and np.allclose(discrete_action([1, 4]), [0.0, 0.0])
    assert np.allclose(discrete_action([2, 0]), [-1.0, -1.0]) and LANE_CHOICES == (1.0, 0.0, -1.0)

    class DiscreteSpaces(Spaces):
        action_space = gym.spaces.MultiDiscrete([3, len(THROTTLE_BINS)])

    ppo = PPO("MlpPolicy", DiscreteSpaces(), n_steps=64, batch_size=64, seed=0, device="cpu",
              policy_kwargs={"net_arch": [16]})
    rms = RunningMeanStd(shape=(2 * 813,))
    path = tmp_path / "rl9.zip"
    PureRLModel.save(ppo, rms, 10.0, 1e-8, 813, path, None, THROTTLE_BINS)
    stamp_controller(path, OTHER_SIDE_CONTROLLER)
    model = load_policy(path)
    assert model.throttle_bins == THROTTLE_BINS
    for k in range(5):
        lane, throttle = model.predict(np.random.default_rng(k).random(813).astype(np.float32))[0]
        assert lane in LANE_CHOICES and throttle in THROTTLE_BINS
    driver = SUTDriver(path)
    assert not driver.end_to_end and driver.controller is not None


def test_init_needs_a_run_with_the_same_kind_of_actions(tmp_path):
    """rl9ft fine-tunes the discrete rl9; a continuous run (rl1-rl8, whose config may predate the key) cannot seed a
    discrete run, nor the reverse."""
    from scripts.train_rl import init_actions
    from avtest.records import write_json
    discrete, legacy, empty = tmp_path / "rl9", tmp_path / "rl7", tmp_path / "none"
    for folder in (discrete, legacy, empty):
        folder.mkdir()
    write_json(discrete / "config.json", {"actions": "discrete"})
    write_json(legacy / "config.json", {"reward": "progress_go"})        # no "actions" key: continuous
    init_actions(discrete, "discrete")
    init_actions(legacy, "continuous")
    for source, actions in ((discrete, "continuous"), (legacy, "discrete"), (empty, "discrete")):
        with pytest.raises(SystemExit):
            init_actions(source, actions)


def test_rl11s_controller_is_rl10s_with_only_the_side_guards_lane_change_time_changed():
    """--controller yield_other_guard (rl11): rl10's controller (yield_other) whose side guard expects a lane change to
    take 1.5 s; nothing else differs, so a fine-tune from rl10 changes only that (LOG.md, 2026-11-27)."""
    from scripts.train_rl import CONTROLLERS, controller_settings
    from avtest.tactical import TacticalController
    assert "yield_other_guard" in CONTROLLERS
    rl10, rl11 = controller_settings("yield_other"), controller_settings("yield_other_guard")
    assert {k: v for k, v in rl11.items() if rl10.get(k) != v} == {"guard_change_s": 1.5}
    assert set(rl10) <= set(rl11)
    assert TacticalController(**rl11).guard_change_s == 1.5 and TacticalController(**rl10).guard_change_s is None
