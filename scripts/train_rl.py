"""Train an end-to-end driver by pure reinforcement learning: PPO from random weights, no teacher (avtest.pure_rl;
author's decision, LOG.md 2026-11-11). Resumable sessions; the same command continues a run.

    .venv\\Scripts\\python.exe -m scripts.train_rl --name rl1 --hours 8
    .venv\\Scripts\\python.exe -m scripts.train_rl --name rl1 --check        # few-minute pipeline check

The policy sees what d17 sees (813 sensor values with the lane model, plus their change over 0.2 s) and drives
MetaDrive directly. The reward is avtest.pure_rl's "progress_stall" reward: 1 point per metre along the route, counted
up to 60 km/h, -10 for a collision or leaving the road, -0.3 per step of standing still with nothing in the path
within 25 m, +20 for arriving, -30 for stuck or timeout. rl1 used the evaluation reward, which made braking until
"stuck" the best a beginner could do; rl2 used "progress" (no standstill cost) and learned to stop once an event
object came into view (LOG.md, 2026-11-12); --reward reproduces either. Every episode is a training scene of
T1, T2 or T3 (equal shares), made easier at the start: the
difficulty (traffic density, event intensity, event distance and speed) ramps from 0.3 to 1 over the first
``curriculum_steps``. Observations and rewards are normalised with running statistics (VecNormalize); the
observation statistics are saved inside every driver file. The learning rate falls linearly from ``lr_start`` to
``lr_end`` over ``lr_decay_steps`` and stays there.

Every chunk (1M steps) the run is saved (model_last.zip, vecnormalize_last.pkl) and logged (train_log.jsonl: training
episode outcomes, PPO diagnostics). Every ``val_every`` chunks the driver is saved as checkpoints/steps_<n>.zip,
validated exactly as d17 was (the 200-scene validation panel as T2, T1 and T3; avtest.progress) with showcase
recordings, and model_best.zip keeps the checkpoint with the best mean of the three tiers. A session ends after
--hours at a chunk boundary, or when runs/driver/<name>/PAUSE exists; STOP saves within ~1,000 steps and exits.
"""
from __future__ import annotations

import argparse
import shutil
import time

import torch  # noqa: F401  (before MetaDrive)
import numpy as np

from avtest.records import JsonlLog, ROOT, control_state, read_json, write_json

DEFAULTS = {"tiers": ["T1", "T2", "T3"], "tier_weights": [1, 1, 1], "envs": 6, "chunk_steps": 1_000_000,
            "val_every": 2, "curriculum_steps": 20_000_000, "lr_start": 3e-4, "lr_end": 3e-5,
            "lr_decay_steps": 100_000_000, "n_steps": 1024, "batch_size": 1024, "n_epochs": 5, "gamma": 0.99,
            "gae_lambda": 0.95, "clip_range": 0.2, "ent_coef": 0.0, "vf_coef": 0.5, "max_grad_norm": 0.5,
            "target_kl": 0.03, "net": [512, 512, 512], "log_std_init": -0.5, "clip_obs": 10.0,
            "norm_reward": True, "seed": 0, "val_panel": 200, "val_workers": 4, "reward": "progress_stall"}
LEGACY = {"reward": "rl1"}      # settings of runs whose config.json predates the key (rl1)
PPO_KEYS = ("n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef",
            "max_grad_norm", "target_kl")


def difficulty(steps: int, cfg: dict) -> float:
    """0.3 -> 1.0 linearly over curriculum_steps, then 1.0."""
    return 1.0 if steps >= cfg["curriculum_steps"] else 0.3 + 0.7 * steps / cfg["curriculum_steps"]


def learning_rate(steps: int, cfg: dict) -> float:
    """lr_start -> lr_end linearly over lr_decay_steps, then lr_end."""
    f = min(steps / cfg["lr_decay_steps"], 1.0)
    return cfg["lr_start"] + f * (cfg["lr_end"] - cfg["lr_start"])


def saved_steps(path) -> int:
    """Steps done by the saved run (0 if none); read from the model file, since a STOP within a chunk saves steps
    the log does not record."""
    import json
    import zipfile
    if not path.exists():
        return 0
    with zipfile.ZipFile(path) as z:
        return int(json.loads(z.read("data"))["num_timesteps"])


def save_driver(model, venv, path) -> None:
    """The policy as a driver file (avtest.policy.PureRLModel) recording that no controller acts on it."""
    from avtest.policy import PureRLModel
    from avtest.sim import E2E_OBS_DIM
    from avtest.tactical import END_TO_END, stamp_controller
    PureRLModel.save(model, venv.obs_rms, venv.clip_obs, venv.epsilon, E2E_OBS_DIM, path)
    stamp_controller(path, END_TO_END)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True)
    p.add_argument("--hours", type=float, default=8.0)
    p.add_argument("--envs", type=int, default=DEFAULTS["envs"])
    p.add_argument("--check", action="store_true", help="tiny run through every step (2 chunks), then exits")
    p.add_argument("--until", type=int, default=None, help="stop once this many steps are done (default: no limit)")
    p.add_argument("--reward", choices=("progress_stall", "progress", "rl1"), default=DEFAULTS["reward"],
                   help="training reward (avtest.pure_rl); progress and rl1 are kept to reproduce rl2 and rl1")
    args = p.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import ConstantSchedule
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize
    from avtest import progress
    from avtest.pure_rl import env_fn
    from scripts.train_driver import make_monitor, ppo_diagnostics

    cfg = dict(DEFAULTS, envs=args.envs, reward=args.reward)
    out = ROOT / "runs/driver" / args.name
    stop_at = None
    if args.check:
        cfg.update(envs=2, chunk_steps=512, val_every=1, curriculum_steps=1024, n_steps=128, batch_size=128,
                   val_panel=4, val_workers=2)
        out, stop_at = out.with_name(args.name + "_check"), 1024
    stop_at = args.until or stop_at
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        if dict(LEGACY, **read_json(out / "config.json")) != cfg:
            raise SystemExit(f"{out} has a different config; use a new --name")
    else:
        write_json(out / "config.json", cfg)
    log = JsonlLog(out / "train_log.jsonl")
    history = log.read()
    best = max((h["val_all_success"] for h in history if h.get("val_all_success") is not None), default=-1.0)
    resume_steps = saved_steps(out / "model_last.zip")

    def simulators(steps: int):
        """The training environments; different scenario streams every session and after every validation,
        reproducible from the step count."""
        return VecMonitor(SubprocVecEnv([env_fn(tuple(cfg["tiers"]), tuple(cfg["tier_weights"]),
                                                cfg["seed"] + 1000 * i + steps // 1000, cfg["reward"])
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
          f"budget {args.hours} h", flush=True)

    def session_over() -> str | None:
        return control_state(out) or ("hours used" if time.time() - started > args.hours * 3600 else None)

    try:
        while stop_at is None or model.num_timesteps < stop_at:
            if session_over():
                print(f"session ends ({session_over()}); continue with the same command", flush=True)
                break
            d, lr = difficulty(model.num_timesteps, cfg), learning_rate(model.num_timesteps, cfg)
            venv.env_method("set_difficulty", d)
            model.lr_schedule = ConstantSchedule(lr)
            monitor = make_monitor(out)
            t0 = time.time()
            model.learn(total_timesteps=cfg["chunk_steps"], reset_num_timesteps=False, progress_bar=False,
                        callback=monitor)
            train_s = time.time() - t0
            model.save(out / "model_last.zip")
            venv.save(str(out / "vecnormalize_last.pkl"))
            if monitor.stopped:
                print(f"STOP: saved at {model.num_timesteps:,} steps; continue with the same command", flush=True)
                break
            done = model.num_timesteps
            row = {"steps": done, "difficulty": d, "learning_rate": lr, "train_s": train_s,
                   "steps_per_s": cfg["chunk_steps"] / train_s, **monitor.summary(), **ppo_diagnostics(model),
                   "utc": time.time()}
            chunk = round(done / cfg["chunk_steps"])
            if chunk % cfg["val_every"] == 0:
                label = f"steps_{done:010d}"
                (out / "checkpoints").mkdir(exist_ok=True)
                checkpoint = out / "checkpoints" / f"{label}.zip"
                save_driver(model, venv, checkpoint)
                # the training simulators are closed while validation runs its own (about 350 MB each), then
                # replaced by fresh ones; PPO starts new episodes on them
                venv.venv.close()
                report = progress.checkpoint_report(checkpoint, out, label, workers=cfg["val_workers"],
                                                    panel=cfg["val_panel"], tier=progress.TIER,
                                                    t1_panel=cfg["val_panel"], t3_panel=cfg["val_panel"])
                report["val_all_success"] = float(np.mean([report["val_t1_success"], report["val_success"],
                                                           report["val_t3_success"]]))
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
            stuck = row["train_outcomes"].get("stuck", 0) / row["train_episodes"] if row["train_episodes"] else None
            print(f"{done:>12,} steps | difficulty {d:.2f} | lr {lr:.1e} | train episodes {row['train_episodes']} "
                  f"success {progress.pct(row['train_success'])} stuck {progress.pct(stuck)} route "
                  f"{progress.pct(row['train_mean_route_completion'])} return {row['train_mean_return'] or 0:.1f}"
                  f"{val} | {row['steps_per_s']:.0f} steps/s", flush=True)
    finally:
        venv.close()


if __name__ == "__main__":
    main()
