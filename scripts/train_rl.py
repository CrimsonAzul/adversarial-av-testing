"""Train an end-to-end driver by pure reinforcement learning: PPO from random weights, no teacher (avtest.pure_rl;
author's decision, LOG.md 2026-11-11). Resumable sessions; the same command continues a run.

    .venv\\Scripts\\python.exe -m scripts.train_rl --name rl4 --hours 200
    .venv\\Scripts\\python.exe -m scripts.train_rl --name rl4 --check        # few-minute pipeline check

The policy sees what d17 sees (813 sensor values with the lane model, plus their change over 0.2 s) and drives
MetaDrive directly; its steering moves at most ``steer_rate`` (0.1 of full lock) per step, a limit saved in every
driver file. The reward is avtest.pure_rl's "progress_pass" reward: 1 point per metre along the route, counted up to
60 km/h, -10 for a collision or leaving the road, -0.3 per step of standing still with nothing in the path within
25 m, 3 points per metre moved sideways towards a free lane while the ego's lane is blocked, +20 for arriving, -30
for stuck or timeout; from rl5 ("progress_go") the standstill cost grows to 0.6 with the brake fully applied.
--tiers picks the tiers to train on (rl5: T1 alone, the tier d17 is qualified on).

From rl6 the policy decides and a controller steers: its outputs are a lane command and throttle/brake, and the
driver file records the controller, so SUTDriver drives it as it drove d8-d13. --controller "yield_other" (from rl7,
the default) is the imitation driver d13's controller (lane keeping, emergency braking, lane-change guards) with a
lane command towards a side with no lane turned to the other side; "yield" is rl6's, which kept the lane instead.
"yield_commit" (rl8) adds lane-change commitment with re-arming: a change runs to the new lane once started, and the
next needs the command back at "keep" first. "yield_other_guard" (rl11) is "yield_other" whose side guard expects
a lane change to take 1.5 s instead of 3 s (tactical.GUARD_TIME_CONTROLLER).

--actions discrete (rl9) makes the policy choose a lane (left / keep / right) and one of 9 throttle levels
(avtest.policy.THROTTLE_BINS) instead of outputting two numbers; the driver file records the levels. It needs a
controller. --init works only between runs with the same kind of actions (rl9ft: from rl9).
--controller none gives rl1-rl5's end-to-end driver, which steers itself.

--init <run> starts a new run from another run's saved weights, observation statistics and lesson reached (rl7:
from rl6); the lesson's chunk count starts again from 0, and config.json records the source. --init-model best
takes the run's best validated checkpoint instead of its last state, and --lr fixes the learning rate (rl7ft:
fine-tuning rl7's best checkpoint at 3e-5).

The driver is taught in lessons (avtest.pure_rl.LESSONS), each a kind of training scene: the road alone, then
traffic, an obstacle in another lane, an obstacle in its own lane, a braking lead vehicle, a cut-in, and last the full
scene distribution it is validated and qualified on. 70% of episodes come from the current lesson and 30% from earlier
ones. Training moves on when the driver has succeeded in ``lesson_gates`` of its last ``lesson_window`` episodes of
the current lesson (LessonGate), so it never faces a skill before the ones it builds on, and the log shows which
skill it is learning. Earlier runs (LOG.md, 2026-11-12) met every kind of scene from the first step, made easier by a
schedule of step counts: rl1 learned to brake, rl2 to stop once an event object came into view, and rl3 chattered
its steering and never passed an obstacle. --curriculum steps, --steer-rate 0 and --reward reproduce them.

Observations and rewards are normalised with running statistics (VecNormalize); the observation statistics are saved
inside every driver file. The learning rate falls linearly from ``lr_start`` to ``lr_end`` over ``lr_decay_steps``
and stays there.

Every chunk (1M steps) the run is saved (model_last.zip, vecnormalize_last.pkl, curriculum.json, and driver_last.zip
for scripts.watch_driver) and logged (train_log.jsonl: training episode outcomes, also per lesson and per event, the
mean steering change per step, PPO diagnostics). In the last lesson, every ``val_every`` chunks the driver is saved as
checkpoints/steps_<n>.zip, validated exactly as d17 was (the 200-scene validation panel as T2, T1 and T3;
avtest.progress) with showcase recordings, and model_best.zip keeps the checkpoint with the best mean over the
tiers it trains on.

A session ends after --hours at a chunk boundary, when runs/driver/<name>/PAUSE exists, or by itself (stop_reason;
--no-stop turns this off): when a lesson is not passed within ``lesson_patience`` chunks, or when the best validation
result is ``val_patience`` validations old. STOP saves within ~1,000 steps and exits.
"""
from __future__ import annotations

import argparse
from collections import deque
import shutil
import time

import torch  # noqa: F401  (before MetaDrive)
import numpy as np

from avtest.pure_rl import LESSONS
from avtest.records import JsonlLog, ROOT, control_state, read_json, write_json

DEFAULTS = {"tiers": ["T1", "T2", "T3"], "tier_weights": [1, 1, 1], "envs": 6, "chunk_steps": 1_000_000,
            "val_every": 2, "curriculum_steps": 20_000_000, "lr_start": 3e-4, "lr_end": 3e-5,
            "lr_decay_steps": 100_000_000, "n_steps": 1024, "batch_size": 1024, "n_epochs": 5, "gamma": 0.99,
            "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.0, "vf_coef": 0.5, "max_grad_norm": 0.5,
            "target_kl": 0.03, "net": [512, 512, 512], "log_std_init": -0.5, "clip_obs": 10.0,
            "norm_reward": True, "seed": 0, "val_panel": 200, "val_workers": 4, "reward": "progress_go",
            "steer_rate": None, "controller": "yield_other", "init": None, "init_model": "last", "actions": "continuous", "curriculum": "lessons", "first_lesson": LESSONS[0],
            "lesson_gates": {"road": 0.8, "traffic": 0.8, "obstacle_beside": 0.7, "obstacle_ahead": 0.7,
                             "lead_brake": 0.7, "cut_in": 0.7},
            "lesson_window": 400, "lesson_patience": 20, "val_patience": 10}
LESSON_KEYS = ("first_lesson", "lesson_gates", "lesson_window", "lesson_patience", "val_patience")
# settings of runs whose config.json predates a key (rl1-rl3)
LEGACY = {"reward": "rl1", "steer_rate": None, "controller": "none", "init": None, "init_model": "last",
          "actions": "continuous",
          "curriculum": "steps", **{k: None for k in LESSON_KEYS}}
VAL_KEY = {"T1": "val_t1_success", "T2": "val_success", "T3": "val_t3_success"}
CONTROLLERS = ("yield_other_guard", "yield_commit", "yield_other", "yield", "guard", "aeb", "plain", "none")
INIT_FILES = ("model_last.zip", "vecnormalize_last.pkl", "curriculum.json")
PPO_KEYS = ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef",
            "max_grad_norm", "target_kl")


def difficulty(steps: int, cfg: dict) -> float:
    """--curriculum steps: 0.3 -> 1.0 linearly over curriculum_steps, then 1.0."""
    return 1.0 if steps >= cfg["curriculum_steps"] else 0.3 + 0.7 * steps / cfg["curriculum_steps"]


def learning_rate(steps: int, cfg: dict) -> float:
    """lr_start -> lr_end linearly over lr_decay_steps, then lr_end."""
    f = min(steps / cfg["lr_decay_steps"], 1.0)
    return cfg["lr_start"] + f * (cfg["lr_end"] - cfg["lr_start"])


class LessonGate:
    """Decides when training moves to the next lesson: when the driver succeeded in ``gates[lesson]`` of its last
    ``window`` episodes of the current lesson (review episodes of earlier lessons do not count). The last lesson has
    no gate. Success is measured in training, with the action noise PPO explores with."""

    def __init__(self, lesson: str, gates: dict, window: int):
        self.lesson, self.gates, self.recent = lesson, gates, deque(maxlen=window)

    def record(self, lesson: str, success: bool) -> str | None:
        """Count one finished episode of ``lesson``; the new lesson if it passes the gate, else None."""
        gate = self.gates.get(self.lesson)
        if gate is None or lesson != self.lesson:
            return None
        self.recent.append(bool(success))
        if len(self.recent) < self.recent.maxlen or sum(self.recent) < gate * len(self.recent):
            return None
        self.lesson = LESSONS[LESSONS.index(self.lesson) + 1]
        self.recent.clear()
        return self.lesson

    @property
    def share(self) -> float | None:
        """Success share of the episodes counted so far towards the current gate."""
        return sum(self.recent) / len(self.recent) if self.recent else None


def gate_callback(gate: LessonGate, on_pass):
    """The PPO callback that feeds finished training episodes to ``gate`` and switches the simulators' lesson."""
    from stable_baselines3.common.callbacks import BaseCallback

    class Gate(BaseCallback):
        def _on_step(self) -> bool:
            for info, done in zip(self.locals["infos"], self.locals["dones"]):
                if done and info.get("lesson"):
                    lesson = gate.record(info["lesson"], info.get("outcome") == "success")
                    if lesson:
                        self.training_env.env_method("set_lesson", lesson)
                        on_pass(self.num_timesteps, lesson)
            return True

    return Gate()


def stop_reason(lesson: str | None, chunks_in_lesson: int, history: list, cfg: dict) -> str | None:
    """Why a lessons run should end by itself, or None: a gated lesson not passed within lesson_patience chunks
    (the driver is not learning that skill: diagnose it), or, in the last lesson, a best validation result that is
    val_patience validations old (training has stopped improving: qualify model_best.zip)."""
    if lesson is None:
        return None
    if lesson in cfg["lesson_gates"]:
        if chunks_in_lesson >= cfg["lesson_patience"]:
            return f"stalled: lesson '{lesson}' not passed in {chunks_in_lesson} chunks"
        return None
    vals = [h["val_all_success"] for h in history if h.get("val_all_success") is not None]
    if vals and len(vals) - 1 - int(np.argmax(vals)) >= cfg["val_patience"]:
        return f"plateau: best validation mean {max(vals):.1%} is {cfg['val_patience']} validations old"
    return None


def saved_steps(path) -> int:
    """Steps done by the saved run (0 if none); read from the model file, since a STOP within a chunk saves steps
    the log does not record."""
    import json
    import zipfile
    if not path.exists():
        return 0
    with zipfile.ZipFile(path) as z:
        return int(json.loads(z.read("data"))["num_timesteps"])


def controller_settings(name: str) -> dict | None:
    """The TacticalController settings of --controller ``name``; None for "none" (end to end)."""
    from avtest import tactical
    return {"yield_other_guard": tactical.GUARD_TIME_CONTROLLER,
            "yield_commit": tactical.COMMIT_CONTROLLER, "yield_other": tactical.OTHER_SIDE_CONTROLLER, "yield": tactical.YIELD_CONTROLLER,
            "guard": tactical.GUARD_CONTROLLER, "aeb": tactical.AEB_CONTROLLER, "plain": tactical.SUT_CONTROLLER,
            "none": None}[name]


def init_actions(source, actions: str) -> None:
    """--init only between runs whose policies have the same outputs: a continuous run's weights do not fit a
    discrete policy, and the reverse."""
    if not (source / "config.json").exists():
        raise SystemExit(f"{source} has no config.json")
    theirs = dict(LEGACY, **read_json(source / "config.json"))["actions"]
    if theirs != actions:
        raise SystemExit(f"{source.name} has {theirs} actions; --init needs a run with {actions} actions")


def init_from(source, out, model: str = "last") -> None:
    """Copy a run's weights, observation statistics and lesson reached into the new run folder ``out``, which must
    not hold a model yet; the lesson's chunk count starts again from 0. ``model`` "best" takes model_best.zip (the
    best validated checkpoint, with its optimizer state) instead of model_last.zip, and the observation
    normalisation that checkpoint recorded; the reward normalisation, which checkpoints do not keep, comes from
    the run's last state."""
    if (out / "model_last.zip").exists():
        raise SystemExit(f"{out} already has a model; --init only starts a new run")
    weights = "model_best.zip" if model == "best" else "model_last.zip"
    missing = [name for name in (weights, *INIT_FILES[1:]) if not (source / name).exists()]
    if missing:
        raise SystemExit(f"{source} has no {', '.join(missing)}")
    shutil.copy2(source / weights, out / "model_last.zip")
    if model == "best":
        import json
        import zipfile
        import gymnasium as gym
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        from avtest.policy import PURE_RL_ENTRY

        class Spaces(gym.Env):          # VecNormalize is loaded and saved against an environment of its shape
            observation_space = gym.spaces.Box(-1.0, 1.0, (2 * 813,), np.float32)
            action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

            def reset(self, *, seed=None, options=None):
                return np.zeros(2 * 813, np.float32), {}

            def step(self, action):
                return np.zeros(2 * 813, np.float32), 0.0, True, False, {}

        with zipfile.ZipFile(source / weights) as archive:
            meta = json.loads(archive.read(PURE_RL_ENTRY))
        stats = VecNormalize.load(str(source / "vecnormalize_last.pkl"), DummyVecEnv([Spaces]))
        stats.obs_rms.mean = np.asarray(meta["mean"], dtype=np.float64)
        stats.obs_rms.var = np.asarray(meta["var"], dtype=np.float64)
        stats.save(str(out / "vecnormalize_last.pkl"))
    else:
        shutil.copy2(source / "vecnormalize_last.pkl", out / "vecnormalize_last.pkl")
    state = read_json(source / "curriculum.json")
    write_json(out / "curriculum.json", dict(state, chunks=0, init=source.name, init_model=model))


def save_driver(model, venv, path, steer_rate: float | None, controller: str = "none",
                actions: str = "continuous") -> None:
    """The policy as a driver file (avtest.policy.PureRLModel) recording its steering rate limit and the controller
    it was trained with (or that none acts on it)."""
    from avtest.policy import PureRLModel
    from avtest.sim import E2E_OBS_DIM
    from avtest.tactical import END_TO_END, stamp_controller
    from avtest.policy import THROTTLE_BINS
    PureRLModel.save(model, venv.obs_rms, venv.clip_obs, venv.epsilon, E2E_OBS_DIM, path, steer_rate,
                     THROTTLE_BINS if actions == "discrete" else None)
    stamp_controller(path, controller_settings(controller) or END_TO_END)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True)
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--envs", type=int, default=DEFAULTS["envs"])
    p.add_argument("--check", action="store_true", help="tiny run through every step (2 chunks), then exits")
    p.add_argument("--until", type=int, default=None, help="stop once this many steps are done (default: no limit)")
    p.add_argument("--reward", choices=("progress_corner", "progress_go", "progress_pass", "progress_stall", "progress",
                                        "rl1"),
                   default=DEFAULTS["reward"],
                   help="training reward (avtest.pure_rl); the others are kept to reproduce rl4, rl3, rl2 and rl1")
    p.add_argument("--tiers", nargs="+", choices=("T1", "T2", "T3"), default=DEFAULTS["tiers"],
                   help="tiers to train on, in equal shares; the best checkpoint is chosen on these tiers")
    p.add_argument("--steer-rate", type=float, default=0.0,
                   help="end to end only: largest steering change per step, of full lock (rl4, rl5: 0.1); 0: no limit")
    p.add_argument("--controller", choices=CONTROLLERS, default=DEFAULTS["controller"],
                   help="controller that steers on the policy's lane command; none: the policy steers (rl1-rl5)")
    p.add_argument("--curriculum", choices=("lessons", "steps"), default=DEFAULTS["curriculum"],
                   help="lessons with gates, or rl1-rl3's difficulty schedule by step count")
    p.add_argument("--no-stop", action="store_true", help="do not end the session on a stalled lesson or a plateau")
    p.add_argument("--init", default=None, help="start a new run from this run's weights and lesson (rl7: rl6)")
    p.add_argument("--init-model", choices=("last", "best"), default=DEFAULTS["init_model"],
                   help="with --init: the run's last state, or its best validated checkpoint")
    p.add_argument("--actions", choices=("continuous", "discrete"), default=DEFAULTS["actions"],
                   help="discrete: a lane choice and a throttle level (rl9); continuous: two numbers (rl1-rl8)")
    p.add_argument("--lr", type=float, default=None,
                   help="a fixed learning rate in place of the lr_start -> lr_end schedule (fine-tuning)")
    args = p.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import ConstantSchedule
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
    from avtest import progress
    from avtest.pure_rl import env_fn
    from scripts.train_driver import make_monitor, ppo_diagnostics

    cfg = dict(DEFAULTS, envs=args.envs, reward=args.reward, steer_rate=args.steer_rate or None,
               curriculum=args.curriculum, tiers=sorted(set(args.tiers)), tier_weights=[1] * len(set(args.tiers)),
               controller=args.controller, init=args.init, init_model=args.init_model, actions=args.actions)
    if cfg["actions"] == "discrete" and cfg["controller"] == "none":
        raise SystemExit("--actions discrete needs a controller")
    if cfg["init"]:
        init_actions(ROOT / "runs/driver" / cfg["init"], cfg["actions"])
    if args.lr is not None:
        cfg.update(lr_start=args.lr, lr_end=args.lr)
    if cfg["controller"] != "none" and cfg["steer_rate"] is not None:
        raise SystemExit("--steer-rate applies to --controller none only")
    lessons = cfg["curriculum"] == "lessons"
    if not lessons:
        cfg.update({k: None for k in LESSON_KEYS})
    out = ROOT / "runs/driver" / args.name
    stop_at = None
    if args.check:
        cfg.update(envs=2, chunk_steps=512, val_every=1, curriculum_steps=1024, n_steps=128, batch_size=128,
                   val_panel=4, val_workers=2)
        if lessons:     # start one lesson before the last and pass it on the first episode, so validation runs too
            cfg.update(first_lesson=LESSONS[-2], lesson_window=1, lesson_gates={k: 0.0 for k in LESSONS[:-1]})
        out = out.with_name(args.name + "_check")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        if dict(LEGACY, **read_json(out / "config.json")) != cfg:
            raise SystemExit(f"{out} has a different config; use a new --name")
    else:
        if cfg["init"]:
            init_from(ROOT / "runs/driver" / cfg["init"], out, cfg["init_model"])
        write_json(out / "config.json", cfg)
    log = JsonlLog(out / "train_log.jsonl")
    history = log.read()
    best = max((h["val_all_success"] for h in history if h.get("val_all_success") is not None), default=-1.0)
    resume_steps = saved_steps(out / "model_last.zip")
    stop_at = args.until or (resume_steps + 1024 if args.check else None)
    # the lesson reached, the chunks spent in it, and when each lesson was passed
    state = read_json(out / "curriculum.json") if (out / "curriculum.json").exists() else \
        {"lesson": cfg["first_lesson"], "chunks": 0, "passed": []}
    gate = LessonGate(state["lesson"], cfg["lesson_gates"], cfg["lesson_window"]) if lessons else None

    def lesson_passed(steps: int, lesson: str) -> None:
        state.update(lesson=lesson, chunks=0)
        state["passed"].append([int(steps), lesson])
        write_json(out / "curriculum.json", state)
        print(f"{steps:>12,} steps | lesson passed; next: {lesson}", flush=True)

    def simulators(steps: int):
        """The training environments; different scenario streams every session and after every validation,
        reproducible from the step count."""
        return VecMonitor(SubprocVecEnv([env_fn(tuple(cfg["tiers"]), tuple(cfg["tier_weights"]),
                                                cfg["seed"] + 1000 * i + steps // 1000, cfg["reward"],
                                                cfg["steer_rate"], controller_settings(cfg["controller"]),
                                                cfg["actions"] == "discrete")
                                         for i in range(cfg["envs"])], start_method="spawn"))

    venv = simulators(resume_steps)
    if (out / "model_last.zip").exists():
        venv = VecNormalize.load(str(out / "vecnormalize_last.pkl"), venv)
        venv.training = True
        model = PPO.load(out / "model_last.zip", env=venv, device="cpu", **{k: cfg[k] for k in PPO_KEYS})
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=cfg["norm_reward"], clip_obs=cfg["clip_obs"],
                            gamma=cfg["gamma"])
        model = PPO("MlpPolicy", venv, seed=cfg["seed"], device="cpu", verbose=0,
                    learning_rate=cfg["lr_start"],
                    policy_kwargs={"net_arch": {"pi": cfg["net"], "vf": cfg["net"]},
                                   "log_std_init": cfg["log_std_init"]},
                    **{k: cfg[k] for k in PPO_KEYS})
    started = time.time()
    print(f"pure-RL driver {out.name}: {model.num_timesteps:,} steps done; {cfg['envs']} environments; session "
          f"budget {args.hours} h" + (f"; lesson {state['lesson']}" if lessons else ""), flush=True)

    def session_over() -> str | None:
        return control_state(out) or ("hours used" if time.time() - started > args.hours * 3600 else None)

    try:
        while stop_at is None or model.num_timesteps < stop_at:
            if session_over():
                print(f"session ends ({session_over()}); continue with the same command", flush=True)
                break
            d = 1.0 if lessons else difficulty(model.num_timesteps, cfg)
            lr = learning_rate(model.num_timesteps, cfg)
            venv.env_method("set_difficulty", d)
            if lessons:
                venv.env_method("set_lesson", gate.lesson)
            model.lr_schedule = ConstantSchedule(lr)
            monitor = make_monitor(out)
            t0 = time.time()
            model.learn(total_timesteps=cfg["chunk_steps"], reset_num_timesteps=False, progress_bar=False,
                        callback=[monitor] + ([gate_callback(gate, lesson_passed)] if lessons else []))
            train_s = time.time() - t0
            model.save(out / "model_last.zip")
            venv.save(str(out / "vecnormalize_last.pkl"))
            save_driver(model, venv, out / "driver_last.zip", cfg["steer_rate"], cfg["controller"], cfg["actions"])
            if monitor.stopped:
                print(f"STOP: saved at {model.num_timesteps:,} steps; continue with the same command", flush=True)
                break
            done = model.num_timesteps
            row = {"steps": done, "difficulty": d, "learning_rate": lr, "train_s": train_s,
                   "steps_per_s": cfg["chunk_steps"] / train_s, **monitor.summary(), **ppo_diagnostics(model),
                   "utc": time.time()}
            if lessons:
                state["chunks"] += 1
                write_json(out / "curriculum.json", state)
                row.update(lesson=gate.lesson, lesson_chunks=state["chunks"], lesson_window_success=gate.share,
                           lesson_window_episodes=len(gate.recent))
            chunk = round(done / cfg["chunk_steps"])
            if chunk % cfg["val_every"] == 0 and (not lessons or gate.lesson == LESSONS[-1]):
                label = f"steps_{done:010d}"
                (out / "checkpoints").mkdir(exist_ok=True)
                checkpoint = out / "checkpoints" / f"{label}.zip"
                save_driver(model, venv, checkpoint, cfg["steer_rate"], cfg["controller"], cfg["actions"])
                # the training simulators are closed while validation runs its own (about 350 MB each), then
                # replaced by fresh ones; PPO starts new episodes on them
                venv.venv.close()
                report = progress.checkpoint_report(checkpoint, out, label, workers=cfg["val_workers"],
                                                    panel=cfg["val_panel"], tier=progress.TIER,
                                                    t1_panel=cfg["val_panel"], t3_panel=cfg["val_panel"])
                report["val_all_success"] = float(np.mean([report[VAL_KEY[t]] for t in cfg["tiers"]]))
                row.update(report)
                if report["val_all_success"] > best:
                    best = report["val_all_success"]
                    shutil.copy2(checkpoint, out / "model_best.zip")
                row["best_val_all_success"] = best
                venv.venv = simulators(done)
                model._last_obs = None
            log.append(row)
            progress.chart(log.read(), "steps", "training steps", out / "progress.png", f"{out.name}: pure RL (PPO)")
            val = (f" | val T1 {progress.pct(row['val_t1_success'])} T2 {progress.pct(row['val_success'])} "
                   f"T3 {progress.pct(row['val_t3_success'])} (best mean {progress.pct(best)})"
                   if "val_success" in row else "")
            n = row["train_episodes"]
            share = {k: (row["train_outcomes"].get(k, 0) / n if n else None)
                     for k in ("stuck", "offroad", "collision")}
            where = f"difficulty {d:.2f}"
            if lessons:
                target = cfg["lesson_gates"].get(gate.lesson)
                where = f"lesson {LESSONS.index(gate.lesson) + 1}/{len(LESSONS)} {gate.lesson}" + \
                    (f": {progress.pct(gate.share)} of its last {len(gate.recent)} episodes (gate {target:.0%})"
                     if target is not None else "")
            print(f"{done:>12,} steps | {where} | all training episodes: success {progress.pct(row['train_success'])} "
                  f"stuck {progress.pct(share['stuck'])} off-road {progress.pct(share['offroad'])} collision "
                  f"{progress.pct(share['collision'])} | steering change {row.get('train_mean_steer_change') or 0:.3f}"
                  f"{val} | {row['steps_per_s']:.0f} steps/s", flush=True)
            reason = None if args.no_stop else \
                stop_reason(gate.lesson if lessons else None, state["chunks"], log.read(), cfg)
            if reason:
                print(f"session ends ({reason}); --no-stop continues regardless", flush=True)
                break
    finally:
        venv.close()


if __name__ == "__main__":
    main()
