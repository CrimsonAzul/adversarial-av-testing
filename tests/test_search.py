"""Search runner on a fake evaluator: budget ledger, matched seeds, pause/resume, report."""
import subprocess
import sys

import numpy as np
import pytest

from avtest import scenario, search
from avtest.records import JsonlLog, ROOT


class FakeEvaluator:
    """Failure when the first two continuous coordinates are both high: a small target region."""

    def __init__(self):
        self.calls = 0

    def evaluate(self, thetas, map_seeds):
        rows = []
        for theta, seed in zip(np.asarray(thetas), map_seeds):
            self.calls += 1
            hit = bool(theta[4] > .8 and theta[5] > .8)
            score = 1.0 if hit else 0.5 * max(0.0, theta[4] + theta[5] - 1.0)
            rows.append({"theta": theta.tolist(), "map_seed": seed, "score": score, "valid_failure": hit,
                         "sut_failed": hit, "avoidable": True, "outcome": "collision" if hit else "success",
                         "wall_s": 0.01})
        return rows


@pytest.fixture
def sut(tmp_path):
    path = tmp_path / "sut.zip"
    path.write_bytes(b"model")
    return path


@pytest.mark.parametrize("method", ["random", "cmaes", "bo"])
def test_ask_tell_run_logs_exact_budget_and_resumes_identically(tmp_path, sut, method):
    whole = tmp_path / "whole"
    search.run(method, 101, "T2", 40, whole, FakeEvaluator(), sut)
    split = tmp_path / "split"
    (split).mkdir()
    (split / "PAUSE").touch()
    with pytest.raises(search.Paused):
        search.run(method, 101, "T2", 40, split, FakeEvaluator(), sut)
    (split / "PAUSE").unlink()
    search.run(method, 101, "T2", 40, split, FakeEvaluator(), sut)
    a, b = JsonlLog(whole / "evaluations.jsonl").read(), JsonlLog(split / "evaluations.jsonl").read()
    assert len(a) == len(b) == 40 and [r["theta"] for r in a] == [r["theta"] for r in b]
    assert [r["map_seed"] for r in a] == search.map_seed_list(101, 40)
    assert [r["index"] for r in a] == list(range(40))


def test_resume_refuses_changed_settings(tmp_path, sut):
    search.run("random", 101, "T2", 8, tmp_path, FakeEvaluator(), sut)
    with pytest.raises(SystemExit):
        search.run("random", 101, "T2", 12, tmp_path, FakeEvaluator(), sut)


def test_rl_adversary_learns_online_within_budget_and_resumes(tmp_path, sut):
    out = tmp_path / "rl"
    evaluator = FakeEvaluator()
    budget = 3 * 24 + 5                              # three PPO updates, then a frozen remainder
    out.mkdir()
    (out / "PAUSE").touch()
    with pytest.raises(search.Paused):
        search.run("rl", 202, "T2", budget, out, evaluator, sut)
    assert evaluator.calls == 0
    (out / "PAUSE").unlink()
    search.run("rl", 202, "T2", budget, out, evaluator, sut)
    rows = JsonlLog(out / "evaluations.jsonl").read()
    assert len(rows) == budget == evaluator.calls
    assert all(0 <= x <= 1 for r in rows for x in r["theta"]) and len(rows[0]["theta"]) == scenario.DIM
    assert (out / "rl/generator.zip").exists() and (out / "done.json").exists()


def test_report_regenerates_from_logs(tmp_path, sut):
    runs = tmp_path / "runs"
    for method in ("random", "cmaes"):
        for seed in (101, 202):
            search.run(method, seed, "T2", 24, runs / f"{method}_s{seed}", FakeEvaluator(), sut)
    out = tmp_path / "report"
    subprocess.run([sys.executable, "-m", "scripts.report", "--runs", str(runs), "--rq4", str(tmp_path / "none"),
                    "--out", str(out), "--budget", "24"], check=True, cwd=ROOT)
    text = (out / "RESULTS.md").read_text(encoding="utf-8")
    assert "cmaes − random, seeds [101, 202]" in text and (out / "discovery.png").exists()


def test_report_primary_contrast_is_unique_valid_failures_per_budget(tmp_path):
    """docs/DESIGN.md, RQ1: the primary metric is unique valid failures per 1,000 evaluations, and the area under the
    discovery curve is secondary. Here RL finds more unique failures than CMA-ES but later, so the two measures
    disagree in sign; the primary line must give the unique-failure difference (it gave AUC until 2026-11-29)."""
    from scripts.report import search_tables
    budget = 10

    def run(fail_at):
        rows = [{"valid_failure": i in fail_at, "sut_failed": i in fail_at, "avoidable": True, "cell": [i],
                 "outcome": "collision"} for i in range(budget)]
        return {"config": {}, "rows": rows, "timing": [], "done": True}

    runs = {"rl": {s: run({6, 7, 8, 9}) for s in (101, 202)},       # 4 unique failures, late: AUC 1.0
            "cmaes": {s: run({0, 1, 2}) for s in (101, 202)},       # 3 unique failures, early: AUC 2.7
            "random": {s: run({5}) for s in (101, 202)}}
    lines = search_tables(runs, tmp_path, budget)
    primary = next(line for line in lines if "Primary contrast" in line)
    assert "rl − cmaes" in primary and "unique valid failures per 10 evaluations 1.00 [1.00, 1.00]" in primary
    secondary = next(line for line in lines if line.startswith("- Secondary"))
    assert "area under the discovery curve -1.70 [-1.70, -1.70]" in secondary


def test_watch_driver_replays_a_runs_scenes_on_their_map_seeds(tmp_path):
    """scripts.watch_driver --run: by default a run's valid failures, or the evaluations named by index, each on the
    θ and map seed it was evaluated with."""
    import json
    from avtest import seeds
    from scripts.watch_driver import run_scenes
    rng = np.random.default_rng(0)
    thetas = scenario.sample(rng, 3)
    map_seeds = [int(seeds.draw(rng, "search")) for _ in range(3)]
    (tmp_path / "config.json").write_text(json.dumps({"method": "rl", "seed": 101, "tier": "T1"}))
    rows = [{"index": i, "theta": thetas[i].tolist(), "map_seed": map_seeds[i], "tier": "T1", "split": "search",
             "outcome": "offroad" if i == 1 else "success", "valid_failure": i == 1} for i in range(3)]
    (tmp_path / "evaluations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    failures = list(run_scenes(tmp_path, None))
    assert len(failures) == 1
    assert failures[0][1].theta == tuple(thetas[1]) and failures[0][1].map_seed == map_seeds[1]
    assert "eval 1" in failures[0][0]
    chosen = list(run_scenes(tmp_path, [0, 2]))
    assert [s.map_seed for _, s in chosen] == [map_seeds[0], map_seeds[2]]


def test_watch_driver_adversary_draws_endless_scenes_from_a_frozen_generator_on_heldout_maps(tmp_path):
    """scripts.watch_driver --adversary: a saved RL generator proposes new scenes without end (20 at a time), on
    held-out map seeds; the same --seed gives the same scenes."""
    import itertools
    import json
    from avtest import seeds
    from avtest.adversaries.rl import RLAdversary
    from scripts.watch_driver import adversary_scenes
    generator = RLAdversary(scenario.DIM, 101, cell=lambda t: scenario.cell(t, "T1"))
    generator.build(lambda thetas: [], budget=1000, used=0)
    generator.save(tmp_path / "rl")
    (tmp_path / "config.json").write_text(json.dumps({"method": "rl", "seed": 101, "tier": "T1"}))
    first = list(itertools.islice(adversary_scenes(tmp_path, seed=0), 25))       # past one chunk of 20
    assert len(first) == 25 and first[-1][0].endswith("scene 25")
    low, high = seeds.SPLITS["heldout"]
    assert all(low <= s.map_seed < high and s.tier == "T1" and 0 <= min(s.theta) <= max(s.theta) <= 1
               for _, s in first)
    again = list(adversary_scenes(tmp_path, seed=0, count=25))
    assert [s.theta for _, s in again] == [s.theta for _, s in first]
