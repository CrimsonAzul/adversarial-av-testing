# Project log

Every step that changes the study: date, what was done, exact command, outcome, decision and reason. Newest entries at the bottom. Results are never copied in by hand; they point to generated reports.

## 2026-10-31 — project start

- New project, started from an empty folder. Requirements from the author: the SUT is the author's own trained driver, and it must be strong on random MetaDrive worlds, since a weak driver makes adversarial search meaningless. The adversary is the contribution. Comparisons are RL vs CMA-ES vs Bayesian optimisation vs random. Final results are due by the end of November 2026. Training and long runs happen overnight, launched by the author.
- Decision: "perfect" is made testable as a preregistered qualification gate inside a declared ODD: ≥ 98% success on 500 held-out random in-ODD scenarios, with a 95% Wilson lower bound ≥ 96%, at the widest of three nested tiers that passes. Reason: no learned policy is perfect on every random world. An ODD plus a random-testing gate is how AV validation states competence, and it makes "rare failures that random testing misses" the adversary's target.
- Decision: plausibility is enforced by construction, through bounded parameter ranges, and validity by avoidability: at least one of three independent reference drivers completes the scene. Reason: a post-hoc plausibility filter needs its own calibration study, which this timeline cannot afford.
- Environment: Python 3.11 venv, CPU PyTorch. The driver and the generator are small MLPs, so the GPU is not needed. MetaDrive, Stable-Baselines3, pycma and scikit-learn. Exact versions are frozen in `requirements.lock.txt`.

## 2026-10-31 — simulator probe, scenario space and pipeline checks

Everything below was measured on the author's laptop (i7-11370H, 16 GB) while it was in normal use. No driver has been trained yet; every run so far is a pipeline check.

- Installed MetaDrive 0.4.3, Stable-Baselines3 2.9.2, CPU torch 2.15.0, cma 4.5.0 and scikit-learn 1.9.1 (`requirements.lock.txt`).
- Probe results:
  - Road layout, lane count and width can change on every reset, with `store_map=False` and an updated `map_config`.
  - IDM and the bundled expert can drive the ego from outside the environment.
  - Extra vehicles can be spawned and moved by a custom manager.
- Speed: about 80 env steps/s per process with traffic density 0.1, versus 281 without traffic. Lidar size makes no difference. The cost is MetaDrive's per-vehicle navigation and physics, so nothing tunable. Consequences: about 10M driver-training steps per 8-hour night on 6 processes; a 1,000-evaluation search run takes about 45–60 minutes on 4 workers; a 500-scene qualification tier, with all references, takes about 1 hour.
- **Decision: events are relative to the ego.** The first version gave event vehicles absolute speeds. A driver slower than the event vehicle never caught up, and the event fired at second 51, at the route's end. Slow references would have "avoided" every event by never meeting it. Now, until the trigger time, the event vehicle drives a set offset ahead at the ego's speed, then takes ego speed + offset (OpenSCENARIO-style). Offset ranges depend on the event type, keeping at least a 7.5 m bumper gap for a same-lane lead vehicle.
- **Decision: off-road no longer includes solid white lines.** MetaDrive ended IDM episodes as "off-road" in mid-lane, 5.7 m from either edge, when a lane change crossed a solid white line near a ramp. Off-road is now: off every lane, onto the sidewalk, or across the yellow centre line. White-line crossings are counted in telemetry.
- **Fix: event vehicles' lane localisation.** IDM finds the vehicle ahead through each object's lane, which the event vehicle never updated. IDM therefore drove into lead vehicles that started 44 m ahead. The event manager now refreshes the vehicle's localisation each step. Reference calibration on 48 random T2 scenes went from 75.0% union success to 97.9% (cautious IDM 95.8%, IDM 83.3%, expert 52.1%). Output: `runs/calibration/T2/summary.json`. Not committed; re-run with `python -m scripts.calibrate_references --tier T2 --scenes 48`.
- **Decision: driver training starts with a DAgger imitation warm start from cautious IDM, then PPO.** Reason: PPO from scratch on lidar is unlikely to reach the 98% gate in about 4 nights. The teacher-reference overlap is disclosed in DESIGN.md. It cannot make failures look valid, because avoidability needs any one of three references.
- Pipeline checks (tiny budgets, untrained check models; results meaningless by design):
  - `pytest`: 16 passed.
  - `scripts.train_driver --check`: 2 chunks with validation; 136–190 steps/s on 2 envs.
  - `scripts.pretrain_bc --check`: 2 rounds; the checkpoint loads into the real training env and PPO continues from it.
  - `scripts.run_search --check`: the RL generator and CMA-ES ran 24 evaluations each with references and replays.
  - `scripts.report`: regenerated tables and figure from the logs.
  - `scripts.qualify --panel 8 --attempt 99`: FAIL, as expected for an untrained model; nothing frozen.
- Published at the author's request: public repository https://github.com/CrimsonAzul/adversarial-av-testing (`main`). Run outputs under `runs/` are not committed. The qualified model and generated reports will be committed when they exist.

## 2026-10-31 — review of all training code, progress recordings

The author asked for every training component to be reviewed and verified, with regular progress recordings for driver training and adversary search. Every pipeline was run end to end on small budgets after the changes; the outputs are under `runs/` and are not committed.

Fixes:
- **Imitation warm start.** Data was kept at full precision on every step: about 2.2M × 259 floats, with peaks near 5 GB of RAM. It now keeps every 2nd step (consecutive 0.1 s frames are nearly identical), stores float16 shards per round on disk, and resumes at the last finished round.
- **Imitation objective.** The negative log-likelihood objective learned the noise level slowly and plateaued at an action error of about 0.10 on a synthetic test. It was replaced by mean-squared-error regression of the mean action, the standard behaviour cloning for a deterministic teacher. Held-out action error on the same test fell to 0.027 (`tests/test_training.py`).
- **PPO after the warm start.** It began with an untrained value network that can wreck the imitated policy. Added: a 300k-step critic-only warm-up with the actor frozen (tested: actor parameters unchanged, critic changed), and `target_kl = 0.02`.
- **PPO STOP.** STOP did not work mid-chunk. A callback now checks STOP every 200 steps, saves `model_last.zip` and exits.
- **Training scenario streams.** Every session restarted the same training scenario sequence. The seeds are now offset by the step count.
- **Validation cost.** Validation used 2 workers per 500k steps, about 13 minutes (≈1/3 overhead). Now: 4 workers every 1M steps.
- **Search timing.** Adversary compute time was never logged, and the report summed per-scene times as wall time. `timing.jsonl` now records simulator seconds and adversary seconds per batch; recording time is kept separate and never charged to a method.
- **BO speed.** BO re-optimised GP hyperparameters before every proposal: about 70–80 s per batch of 4 at 600 points, roughly 4–5 extra hours per run. That was also not what DESIGN.md specifies ("every 10 evaluations"). Now hyperparameters are re-optimised every 10 evaluations and the GP is refit with them fixed in between: 3.8 s per batch on average, and proposals still converge (measured at 600 points).
- **Simulator.** White-line crossings were counted twice per step, because MetaDrive calls the off-road check from both reward and termination. They are now counted once in `step`. Top-down frames were transposed (rotated); recordings are now ego-centred, heading up, at 6 px/m.
- **Report.** A formatting bug would have cut table rows short when timing was missing.

Findings:
- Bullet physics in MetaDrive is not bit-exact across resets. Outcome, step count and trigger step replay identically; minimum TTC differs around 1e-6 relative. The replay check compares outcomes, so it is unaffected (`tests/test_sim.py`).
- MetaDrive allows one engine per process. Production code respects this (one environment per worker), and the tests now keep simulator test modules separate.

New progress records:
- Driver: after every imitation round and every 1M PPO steps, validation on the fixed 200-scene panel (overall, per event type, with and without junctions, outcome counts) and GIF + keyframe recordings of the same 3 showcase scenarios. Outputs: `recordings/<checkpoint>/`, `bc_progress.png` / `progress.png`, `bc_log.jsonl` / `train_log.jsonl`.
- Search: a progress chart every 50 evaluations (discovery curve, severity, failure and invalid rates; RL learning curve), and the RL generator's per-update statistics in `rl/updates.jsonl`. Recordings follow a fixed policy: the first valid failure, then at most one new failure cell per 100 evaluations, each recorded as the SUT failing plus the reference driver that completed the same scene.

Checks: 23 tests pass, including real-simulator tests for replay determinism, event geometry, recording fidelity and the training environment. End-to-end checks ran `pretrain_bc --check` (with a resume), `train_driver --check` (warm-start path with critic warm-up), `run_search --check` (all four methods with recordings) and `report`.

## 2026-11-01 — first overnight training (run d1): far below the gate; reward design error found

Command (author, overnight): `scripts.pretrain_bc --name d1`, then `scripts.train_driver --name d1 --hours 6`. Logs: `runs/driver/d1/bc_log.jsonl`, `train_log.jsonl`, `bc_progress.png`, `progress.png` and `recordings/`. Not committed.

- **Imitation (DAgger, 6 rounds, 740k samples, ~1 h).** Validation success on the 200-scene panel by round: 0%, 29%, 7%, 23%, **52%**, 41.5%. Best is round 4: 71% on scenes without junctions, 49% with. Action error on the training data rose from 0.05 to 0.17 as DAgger added harder states.
- **PPO (7.3M steps, ~6 h).** PPO started from the last imitation round (41.5%), not the best. Validation fell to about 20% and stayed between 5.5% and 23.5% for 7M steps, with no upward trend. Failures were split between collision and off-road. Throughput fell from 559 to about 260 steps/s as the curriculum added traffic, so plan for about 7–8M steps per night, not 11M.
- **Diagnosis: reward design error (mine).** MetaDrive's driving reward is per metre of progress, so a full route is worth hundreds of reward points, while crash, off-road and stuck penalties were only 10. Reckless progress therefore paid more than caution. PPO learned to drive fast: mean time to complete a validation route fell from about 66 s after imitation to about 30 s after PPO, and success fell with it. Recordings show the policy reaching 40 km/h within 4.6 s and touching the centre line.
- **Contributing.** Every 1M-step chunk was evaluated, but PPO always continued from its latest weights; `model_best.zip` kept the best checkpoint (23.5% at 5.3M). The imitation student sees lidar only. The teacher's labels depend on lane-change intentions the student cannot observe, which makes them ambiguous, and imitation plateaued around 50%.
- **Ceiling check needed.** The calibration on 48 T2 scenes gave cautious IDM, the teacher, 95.8% raw, about 97.9% on reference-solvable scenes. That is about the 98% gate itself. Whether 98% is reachable for any driver on this distribution must be measured on a larger panel before the gate decision.
- No qualification attempt was made, and nothing is frozen.

## 2026-11-01 — fixes after run d1 (driver d2 from scratch)

Decisions made after seeing run d1's results. None of them touch the qualification gate, the scenario space or the adversary study, which have no results yet.

- **Reward rebalanced (fixes d1's error).**
  - Progress: 0.05 per metre with lane centring (a whole route is about 15–20).
  - Speed bonus: 0.02 per step at maximum speed.
  - Success: +20.
  - Every failure: −30, now including stuck and timeout, which MetaDrive did not penalise.

  Checked on 3 real lead-brake scenes: cautious IDM succeeds with return ≈ +45.7, full throttle crashes or leaves the road at −17 to −27, and a frozen car is stuck at −30. The same check is now a regression test (`tests/test_sim.py::test_reward_makes_safety_dominate`).
- **Driver input: 4 nearest vehicles added** (relative position and velocity; MetaDrive's `num_others = 4`). The observation goes from 259 to 275 values. Reason: d1's lidar-only student plateaued around 50% and mostly crashed into event vehicles. An object list is what a perception stack hands a real planner, and MetaDrive's own expert policy uses it. Verified that the event vehicle appears in it. This needs a new driver: d2 is trained from scratch, and d1 is kept for comparison.
- **Imitation:** 8 rounds instead of 5. PPO starts from the round with the best validation (d1 started from round 5 at 41.5% instead of round 4 at 52%). Initial PPO noise is σ ≈ 0.22 instead of 0.37.
- **PPO:** learning rate 3e-5 (was 1e-4), 5 epochs (10), clip 0.1 (0.2), target_kl 0.01 (0.02), so PPO refines the warm start instead of overwriting it.
- **Reference ceiling check started:** 200 validation scenes each for T3, T2 and T1, all three references on every scene (`scripts.calibrate_references --scenes 200`). It measures whether the 98% gate is reachable by any driver on this distribution. Results are logged when it finishes.
- Checks: 24 tests pass. `pretrain_bc --name d2 --check` and `train_driver --name d2 --check` ran end to end with the 275-value input and the best-round handover.

## 2026-11-01 — reference ceiling check (200 validation scenes per tier)

Command: `scripts.calibrate_references --tier {T3,T2,T1} --scenes 200` (all three references on every scene). Outputs: `runs/calibration/{T3,T2,T1}_200/summary.json`.

| Tier | Solved by at least one reference | IDM | Cautious IDM | Expert | Best single reference on solvable scenes |
|---|---|---|---|---|---|
| T3 | 77.5% | 48.5% | 63.0% | 46.5% | cautious IDM, 81.3% |
| T2 | 95.0% | 86.0% | 88.0% | 54.5% | cautious IDM, 92.6% |
| T1 | 100% | 99.0% | 96.0% | 62.5% | IDM, 99.0% |

Unsolved scenes by event: T3 cut-in 20/69, lead-brake 11/62, obstacle 14/69; T2 cut-in 9/69, lead-brake 1/62, obstacle 0/69.

Reading:
- On T3, even the privileged rule-based drivers fail often: junctions combined with events defeat them.
- Only on T1 does any driver reach the 98% gate on solvable scenes (IDM 99%).
- The imitation teacher, cautious IDM, completes 81.3% of solvable T3 scenes and 92.6% of solvable T2 scenes. A student imitating it is therefore capped below the gate on T3 and T2.
- Training on T3, as d1 did, imitates a teacher that fails on 37% of the training scenes. The demonstrations include its crashes.

No decision is taken in this entry.

## 2026-11-01 — decision: d2 trains on T2 and drops failed teacher demonstrations

The author chose this after seeing the ceiling check.
- **Training tier T3 → T2** for imitation, PPO and validation, including the showcase recordings. Reason: on T3 the privileged references fail on 22.5% of scenes, and the imitation teacher completes only 81.3% of the solvable ones. A student imitating it cannot approach the 98% gate, and d1's training data included the teacher's crashes on 37% of T3 scenes.
- **Unchanged:** the qualification rule (still T3, then T2, then T1, first pass wins), the gate, the scenario space and the adversary study. On current evidence T1 is the likely qualifying tier: IDM completes 99% of T1 scenes. T2's best reference completes 92.6% of solvable scenes, below the gate.
- **Episodes the teacher drove and failed are dropped** from the imitation data; student-driven DAgger episodes are kept. Tested by forcing a crashing teacher (`tests/test_collect.py`).
- **Validation** now also reports success on its T1-like subset (S/C roads, traffic ≤ 0.10, lead-brake or obstacle), the slice of the panel most comparable to the likely qualifying tier.
- Checks: 25 tests pass; `pretrain_bc --check` and `train_driver --check` ran on T2.

## 2026-11-01 — daytime pilot before any further overnight run (criteria declared before running)

The author asked for every component to be double or triple checked before another overnight run. Checks already done:
- Both training scripts re-read line by line. Validation now takes the training tier explicitly and refuses a mismatch.
- 25 tests pass.
- The teacher was checked through the exact imitation path (clipped labels, T2 training seeds): 40/42 = 95.2% success, labels plausible (steering std 0.12, braking in 5.5% of steps), observations within [0, 1].

Pilot (production settings, scaled down in time):
- `pretrain_bc --name d2 --pilot`: 3 rounds × 240 episodes, validation on the first 100 scenes of the fixed panel.
- Then `train_driver --name d2 --pilot`: production configuration and curriculum, 100k critic warm-up, 2 × 300k PPO chunks, the same validation.

Pass criteria, declared now:
- **C1, DAgger works:** the best validation of rounds 1–2 is higher than round 0's.
- **C2, lane keeping works:** off-road in ≤ 10% of validation scenes in the best round.
- **C3, on track:** best round ≥ 60% validation success on T2 and ≥ 75% on its T1-like subset. Basis: d1, lidar only on T3, peaked at 52% after 5 rounds. A driver that cannot pass 60% after 3 rounds is unlikely to approach the gate overnight.
- **C4, PPO does not collapse:** validation after each PPO chunk is no more than 5 points below the warm start's.
- **C5, no reckless shift:** mean completion time on successful validation scenes stays ≥ 80% of the warm start's (d1's dropped from about 66 s to about 30 s).

Rule: the overnight command is given only if C1–C5 pass. Otherwise the cause is diagnosed and fixed, and the pilot is re-run, during the day.

## 2026-11-01 — pilot 1 result: FAILED (C2, C3); diagnosis

`pretrain_bc --name d2 --pilot` (log: `runs/driver/d2_pilot/bc_log.jsonl`). Validation success by round: 10% → 30% → 31%. Best round: off-road 40/100, collision 25, stuck 4. T1-like subset (7 scenes): 2, 2, then 4 of 7.
- C1 PASS (improves across rounds). **C2 FAIL** (off-road 40% > 10%). **C3 FAIL** (31% < 60%). PPO pilot not run. No overnight run.

Diagnosis (`scripts/diagnose_driver.py`, 30 validation scenes plus an empty-road variant of each; outputs in `runs/diagnose/`):
- Every off-road was the yellow-centre-line flag, with the car near its lane centre and drifting laterally at about 1 m/s. The corner crosses the line at an angle: the student weaves.
- On empty roads (no traffic, event out of reach) the round-2 student completed only 18/30. The teacher completed 30/30 on both the normal and the empty roads. The environment is fine; the student cannot hold its lane.
- Compared with the teacher, the student steered twice as hard (mean |steer| 0.079 vs 0.038), flipped steering direction nearly twice as often (1.0 vs 0.57 per s), and changed lanes on empty roads, where the teacher never does.
- **Wrong hypothesis, corrected.** I first thought the observation lacked lane-relative position. MetaDrive's default observation does contain the offset from the current lane centre; it lacks lane boundaries and any view of the road ahead. Adding a 24-beam lane-line detector and a 24-beam road-edge detector (observation 275 → 320) only moved round-0 empty-road success from 3/30 to 6/30. That is not the main cause. Kept anyway, as a realistic perception input.
- **Undertraining ruled out.** The same round-0 data fitted for 60 instead of 10 epochs changed held-out steering error only from 0.049 to 0.040, and added a steering bias of +0.021.
- **Conclusion.** An MLP copying the teacher's steering feedback loop from sensor features makes steering errors (about 0.04) as large as the corrections lane keeping needs (about ±0.02), and in closed loop these compound into weaving. DAgger corrects this only slowly.

Candidate fix under test (prototype, production code unchanged): **tactical interface** (`avtest/tactical.py`). The policy outputs a lane command (left/keep/right) and throttle/brake; steering comes from the lane-tracking PID controller that MetaDrive's IDM and `LaneChangePolicy` use, with the same gains. This is the learned-planner / classical-controller split of modular driving stacks. The learned part still makes every decision the adversarial events probe.
- Check: the teacher driving only through this interface, using its own labels, succeeds on 40/42 T2 training scenes, identical to the 40/42 it gets with full control. The labels capture its behaviour completely.
- Round-0 student with the interface: **0 off-road** on 30 validation and 30 empty-road scenes (vs 12 and 7 before), but mostly stuck. It under-predicts throttle when slow: about 0.0 at 7 km/h where the teacher applies 1.0. Those states are rare in teacher-driven data, and DAgger is the standard fix.
- Running: the 3-round DAgger pilot with the interface, same budget and same C1–C3 criteria as pilot 1 (`runs/driver/tactical_pilot/pilot_log.jsonl`).

## 2026-11-01 — pilot 2 (tactical interface prototype): imitation criteria PASS

Same budget as pilot 1: 3 rounds × 240 T2 episodes, teacher crashes dropped. The script is a prototype outside `scripts/`; production code is unchanged. Logs: `runs/driver/tactical_pilot/`.
- **My bug, caught before reporting.** The prototype's in-loop validation evaluated only 10 of the 100 scenes (wrong list chunking), so its 60% / 100% figures are void. Round 1 and 2 checkpoints were re-validated on all 100 scenes with an assertion that every scene runs once (`validation_100.jsonl`). The empty-road test (30 scenes) was unaffected.
- **Results (100 validation scenes, T2):**
  - Round 1: 83% (collision 13, stuck 4).
  - Round 2: **85%**. Collision 14, **off-road 1**. Lead-brake 36/37, obstacle 33/36, cut-in 16/27. T1-like subset 7/7. Mean completion time on successes 72 s (the teacher drives at 20 km/h).
  - Empty roads: 29/30 and 27/30. The old design's round-0 student managed 3/30, its round-2 student 18/30.
- **Criteria:** C1 PASS (0% → 83% → 85%), C2 PASS (off-road 1%), C3 PASS (85% ≥ 60%; T1-like 7/7 ≥ 75%, though only 7 scenes).
- The student is near its teacher (cautious IDM completes 88% of random T2 scenes). Cut-ins are the main remaining failure, and PPO has to improve beyond imitation there.
- **Not yet done:** adopting the interface in production code (needs the author's approval, because it changes the SUT's architecture), then the PPO pilot (C4, C5) through the production scripts.

## 2026-11-01 — design adopted; pilot 3 (production scripts): C1, C2, C5 pass; C3 (T1-like part) and C4 fail

The author approved the tactical design (learned lane command + throttle/brake, PID steering). It is now in `avtest/drivers.py` (SUTDriver), `avtest/sim.py` (TrainingEnv) and `scripts/pretrain_bc.py` (tactical labels, lane-change samples weighted 10×, 20 epochs).

New tests (28 pass):
- the controller holds the lane centre and a held "left" command changes lane;
- the teacher driving through its own tactical labels succeeds;
- failed teacher demonstrations are dropped, using a teacher that never moves;
- a reused environment gives identical results before and after other scenarios (no leak between episodes).

Two intermediate test failures were my test's fault: constant throttle reached 64 km/h on a curve, and a lane-change command was held for only one step. Both were traced, not assumed.

Pilot 3 (`pretrain_bc --name d2 --pilot`, then `train_driver --name d2 --pilot`; logs in `runs/driver/d2_pilot/`; pilot 1's folder kept as `d2_pilot1_endtoend`):

| Stage | Validation (100 T2 scenes) | Off-road | Collisions | T1-like (7 scenes) | Mean success time |
|---|---|---|---|---|---|
| Imitation round 0 | 3% (60 stuck) | 0 | 16 | 0/7 | 108 s |
| Imitation round 1 | 77% | 1 | 21 | 7/7 | 78 s |
| Imitation round 2 | 81% | 0 | 18 | 4/7 | 73 s |
| PPO 405k steps | 75% | 0 | 25 | 5/7 | 62 s |
| PPO 707k steps | 75% | 0 | 25 | 6/7 | 60 s |

- C1 PASS, C2 PASS. C3 PASS on T2 (81%) but **FAIL on the T1-like part** (4/7 < 75%). That subset is only 7 scenes, which I under-sized when declaring it; the criterion still stands as written.
- **C4 FAIL**: PPO is 6 points below the warm start, more than the 5 allowed. C5 PASS narrowly: success time is 83% of the warm start's, the limit being 80%.
- **Diagnosis of C4.** PPO trained at curriculum difficulty 0.30–0.32, with gentle events and light traffic. Its training success was 93–95% while validation, at full difficulty, fell. On easy scenes driving faster is safe and earns progress reward sooner, so it sped up (73 → 60 s) and collided more on hard scenes (18 → 25). The curriculum was designed for PPO from scratch; after a competent warm start it trains on the wrong distribution.
- No overnight run.

## 2026-11-01 — pilot 3b: PPO without curriculum after the warm start — C4, C5 pass

- **Fix.** After an imitation warm start, PPO trains at full difficulty from the first step (`scripts/train_driver.py`). From scratch it still uses the curriculum.
- **Re-run from the identical warm start** (imitation round 2, byte-identical file; `runs/driver/d2b_pilot/`):

| Checkpoint | Validation (100 T2 scenes) | Collisions | Training success | Mean success time | T1 (100 scenes) |
|---|---|---|---|---|---|
| Warm start (imitation round 2) | 81% | 18 | — | 73 s | 87% (Wilson 79–92%) |
| PPO 405k | **86%** | 14 | 85% | 66 s | **92%** (85–96%) |
| PPO 707k | **84%** | 15 | 89% | 65 s | **92%** (85–96%) |

- **C4 PASS** (+5 and +3 points, not below −5). **C5 PASS** (success time 89–90% of the warm start's; limit 80%). Training success rose across chunks. PPO diagnostics were stable: approx KL 0.002–0.004, clip fraction 0.11–0.13, explained variance 0.84–0.86.
- **C3's T1-like part remains a declared failure** on its 7-scene subset (imitation round 2: 4/7). The 100-scene T1 measurement made since (87% after imitation, 92% after PPO) is far above the 75% that part of the criterion aimed at. The author is told this explicitly with the overnight command; the criterion is not rewritten.
- **T1 failures after PPO:** 7–8 collisions, mostly broken-down obstacles (37/44 succeed; lead-brake 55/56). Still short of the 98% gate; overnight training is needed to see how far it goes.

Changes for the overnight run, decided now:
- Validation also reports T1 on 100 scenes (the same θ decoded as T1), since T1 is the tier most likely to qualify.
- Imitation rounds 8 → 5 (6 collections of 600 episodes, about 3 h). With the tactical interface, imitation reached 77% after one round, while PPO is adding the most per hour.

Checks before handing over: all tests, plus `pretrain_bc --check` and `train_driver --check` through the new T1 reporting path.

## 2026-11-01 — pre-overnight check: `train_driver --check` did not stop (my bug, fixed)

- **What happened.** The final check (all tests, then both training scripts in `--check` mode) ran for about two hours instead of a few minutes. Tests passed (28), and `pretrain_bc --check` finished normally. `train_driver --check` should stop at 6,144 steps but ran 82,944 steps (41 chunks) until the 40-minute timeout killed it. The killed process's validation workers kept the output pipe open, so the check never reported back.
- **Cause.** When I added `--pilot`, I read the stop condition (`stop_at = total_steps`) *before* `--check` shrank `total_steps` to 6,144. So `--check` ran to the session limit. The pilot set its own limit and the production run uses the full 40M target, so neither was affected; the check was.
- **Fix.** Mode handling moved into `run_settings()` in `scripts/train_driver.py`, which computes the stop condition after every override and refuses `--check` with `--pilot`. New test `test_each_mode_stops_at_its_own_step_count` checks output folder, step limit and panel for production, pilot and both check paths. Restoring the old ordering on purpose makes the test fail (40,000,000 ≠ 6,144), so it does detect this bug.
- **What the overlong run did show.** The new T1 reporting worked on every validation (`val_t1_success` in every row), and recordings and charts were written. Checks now log to files rather than pipes, so leftover workers cannot hide a result.
- **Re-check after the fix (18:34–18:42).** 29 tests pass. `pretrain_bc --check`: teacher round plus one student round, then stops. `train_driver --check`: critic warm-up to 1,024 steps, PPO chunks at 3,072, 5,120 and 7,168, then stops by itself and writes `done.json` (3.4 minutes). Every validation row includes T1 results, there are no errors in any log, and no processes are left. The 0–25% success rates are expected for check-sized training (4 episodes, 1 epoch); the check tests the pipeline, not learning.

## 2026-11-01 — checks of what only the full-size run exercises

`--check` runs the whole pipeline, but small. Before handing over the overnight command I checked what changes with size:
- **Full-size validation (200 T2 + 100 T1 scenes, recordings)**, run once on pilot 3b's best model: 200 and 100 scenes evaluated, T2 86.5% (173/200; 27 collisions, no off-road, stuck or timeout), T1 92% (identical to the pilot's, same 100 scenes, deterministic simulator), all 3 showcase recordings written, 5.6 minutes. By event on T2: lead brake 93%, obstacle 86%, cut-in 79%.
- **Memory:** pilot imitation data was about 50 MB per 240 episodes, so 6 × 600 episodes is about 750 MB (about 1.5 GB at peak while the rounds are concatenated); the laptop has 15.7 GB plus a 16 GB page file. Disk: 47 GB free; the pilots used 256 MB.
- **Hand-off:** both scripts use `runs/driver/d2`, which does not exist yet, so the run starts clean. In PowerShell, PPO starts only if imitation exits with code 0; tested with a clean exit, an exit with stderr output, and an uncaught error.
- **Laptop:** High performance plan, sleep and hibernate set to Never on AC, on AC power, no update restart pending. Risk found: Windows Update may restart between 2:00 and 8:00 (active hours 8:00–2:00). The author is asked to pause updates; the RUNBOOK now lists this.
- **Expected duration:** imitation about 2.5 h (about 12 min collection, up to 10 min fitting and 6 min validation per round); PPO `--hours 5` ends at the first 1M-step boundary after 5 h, so 5–6 h.

## 2026-11-01 — GitHub repository recreated

The repository was deleted and recreated with the same name and the same history (7 commits). Early commits had carried a co-author line naming the AI assistant; rewriting the history removed it from `main`, but GitHub kept the old commits and kept listing the assistant as a contributor. Code and history are unchanged. The federated-learning repository was recreated the same way.

## 2026-11-01/02 — run d2, night 2 (interim: paused at the author's request)

Started 19:52 with the command from RUNBOOK (imitation, then `train_driver --hours 5`). Paused at 00:41 with a `PAUSE` file; the trainer finished validating the 4.3M checkpoint, logged it and exited cleanly. The `PAUSE` file must be removed before resuming with `train_driver --name d2` alone: `pretrain_bc` refuses a folder that already has PPO training, so the chained command would stop at once.

Imitation (6 rounds × 600 episodes, 1 h 36 min in total; validation on the fixed panel, T2 200 scenes, T1 100):

| Round | Samples | T2 | T1 | Lane-change recall |
|---|---|---|---|---|
| 0 (teacher drives) | 194,750 | 67.5% | 76% | 0.82 |
| 1 | 390,463 | 82.0% | 83% | 0.85 |
| 2 | 585,583 | 85.0% | 97% | 0.91 |
| 3 | 775,706 | **91.5%** | 97% | 0.93 |
| 4 | 983,947 | 89.5% | 100% | 0.88 |
| 5 | 1,182,966 | 90.5% | 97% | 0.88 |

Round 3 had the best T2 validation and became PPO's starting point. The best round is chosen on T2, as declared.

PPO (started 21:29; about 50 min per 1M steps plus 5.6 min of validation):

| Steps | Training success | T2 | T1 | T1 failures |
|---|---|---|---|---|
| 301k (critic warm-up) | 88% | — | — | — |
| 1.30M | 89% | 87.5% | 97% | 3 collisions |
| 2.30M | 91% | **91.0%** (best, `model_best.zip`) | 99% | 1 stuck |
| 3.31M | 90% | 89.0% | 99% | 1 stuck |
| 4.31M | 90% | 89.0% | 93% | 5 collisions, 2 stuck |

- T2 has not improved on the warm start (91.5% → 87.5–91.0%). T1 reached 99% at 2.3M and 3.3M, then fell to 93% at 4.3M.
- These are validation results on 100 T1 scenes, not qualification. 99/100 has a Wilson 95% lower bound of about 94.5%, below the gate's 96%. Qualification uses 500 new held-out scenes.

## 2026-11-02 — run d2, PPO session 2: validation fell after 2.3M steps; stopped at 11.8M

Resumed at 01:34 with `train_driver --name d2 --hours 6` after removing `PAUSE`. Seven checkpoints were validated. The 11.3M checkpoint finished validating at 07:33, 5 h 59 min into the session, just inside the 6-hour budget, so a further chunk began (`--hours` is checked only at chunk boundaries). At 08:01 the author needed the laptop, so the run was stopped with a `STOP` file: `model_last.zip` was saved at 11,827,248 steps (510k into the unvalidated chunk) and the trainer exited cleanly. `STOP` was then removed.

| Steps | Training success | Mean return | T2 | T1 | T1 failures | Policy std |
|---|---|---|---|---|---|---|
| 2.30M (session 1, best) | 91% | 35.2 | **91.0%** | 99% | 1 stuck | 0.216 |
| 4.31M (session 1) | 90% | 34.5 | 89.0% | 93% | 5 collisions, 2 stuck | 0.209 |
| 5.31M | 89% | 33.6 | 87.5% | 95% | 4 collisions, 1 stuck | 0.207 |
| 6.31M | 89% | 33.8 | 81.5% | 91% | 7 collisions, 2 stuck | 0.204 |
| 7.31M | 87% | 32.5 | 80.5% | 90% | 8 collisions, 2 stuck | 0.202 |
| 8.31M | 88% | 33.2 | 84.0% | 91% | 7 collisions, 2 off-road | 0.201 |
| 9.31M | 86% | 32.1 | 76.5% | 74% | 24 collisions, 2 off-road | 0.197 |
| 10.32M | 85% | 31.0 | 76.5% | 77% | 21 collisions, 2 off-road | 0.194 |
| 11.32M | 85% | 31.7 | 80.5% | 82% | 17 collisions, 1 off-road | 0.192 |

- PPO is making the driver worse. After 2.3M steps, every measure declines together: T2 91% → 76–80%, T1 99% → 74–82%, training success 91% → 85%, and the mean training return 35.2 → 31.0. Because the return PPO maximises is also falling, this is not the policy exploiting the reward at the expense of success; the updates themselves are degrading it.
- The extra failures are mostly collisions. On T2 cut-ins, success fell from 77% to 68–69%.
- PPO diagnostics stayed within limits: approx KL 0.001–0.015 against `target_kl` 0.01, clip fraction 0.07–0.22, and explained variance 0.78–0.94. Meanwhile the action std fell steadily from 0.223 to 0.192, and the value loss rose from 0.64 to around 2.8–3.3.
- `model_best.zip` is still the 2.3M checkpoint (91.0% T2, 99% T1 on the validation panels), saved 2026-11-01 23:10 and unchanged.
- Continuing this PPO configuration is not worth another night. The next step needs a decision: qualify `model_best.zip` as it is, or first find out why PPO degrades the warm-started policy.

## 2026-11-02 — checks before qualification attempt 1

Decision (author): qualify `runs/driver/d2/model_best.zip`, the 2.3M PPO checkpoint (validation 91.0% T2, 99% T1), rather than train further first.

- **Model identity:** `model_best.zip` and `checkpoints/steps_0002304000.zip` have the same policy weights (compared tensor by tensor; the 3.3M checkpoint differs). The zip files themselves hash differently only because they were written at different times.
- **Same driver code as validation:** qualification and validation both evaluate through `avtest.evaluate.Evaluator` and `drivers.SUTDriver` (tactical policy, deterministic). Qualification also runs all three references on every scene and replays every SUT failure.
- **Gate test added** (`tests/test_core.py::test_qualification_gate_counts_only_solvable_scenes`):
  - 490/500 passes, 489/500 fails;
  - scenes no reference completes are excluded;
  - 49/50 fails on the Wilson bound;
  - no solvable scenes means no pass.
  Loosening the success threshold to 97% or the Wilson threshold to 0.85 makes the test fail. A first version missed the 97% change because its 489/500 case also broke the crash limit; that case now fails only on the success rule.
- **Resume trap fixed in `scripts/qualify.py`:**
  - The panel fingerprint included the model path as typed, so resuming an interrupted attempt with the path spelled differently (`runs/driver/...` vs `runs\driver\...`) would have been refused with "use a new --attempt", wasting the attempt.
  - The fingerprint now identifies the model by its SHA-256 only; the path is still written to `panel.json` for reference.
- **Dry run** (`--attempt 98 --panel 8 --workers 2`, a check panel that is not a qualification attempt; with 8 scenes no tier can pass, so nothing is frozen or appended): 248 s for all three tiers, no errors.

  | Tier | SUT success on solvable scenes | Unsolvable | Wall time per scene |
  |---|---|---|---|
  | T3 | 5/7 (3 collisions in all, 1 on an unsolvable scene) | 1 | 19.5 s |
  | T2 | 7/7 | 1 (SUT collided there) | 17.3 s |
  | T1 | 8/8 | 0 | 9.8 s |

  Rerunning the same command with backslashes in the path continued without rerunning any scene. Running the 3.3M checkpoint on the same attempt was refused ("holds a different panel or model"), so the guard still works. `runs/qualification/attempt98_*` and `attempt99_T2` are pipeline checks, not attempts.
- **Expected duration of attempt 1:** about 40 min (T3) + 35 min (T2) + 20 min (T1) with 4 workers, about 1.5–2 h in all.

## 2026-11-02 — qualification attempt 1: FAIL at every tier

`scripts.qualify --model runs\driver\d2\model_best.zip --attempt 1` (the 2.3M PPO checkpoint, sha256 `035452fb8908…`). It ran from 09:02 to 10:57 with no errors: T3 took 37 min, T2 42 min and T1 36 min. No tier passed, so nothing was frozen (`models/` was not created). Under the DESIGN.md rule, the attempt-1 panel is now development data, and the next test needs a new panel (`--attempt 2`).

| Tier | Solvable scenes | SUT success | Wilson low (gate 0.96) | Collision/off-road (gate 2%) | Failures |
|---|---|---|---|---|---|
| T3 | 417 | 80.3% | 0.763 | 19.2% | 66 collisions, 14 off-road, 2 stuck |
| T2 | 468 | 94.0% | 0.915 | 4.7% | 20 collisions, 2 off-road, 6 stuck |
| T1 | 498 | 95.6% | 0.934 | 4.2% | 21 collisions, 1 stuck |

**What fails on T1** (22 failures, 20 of them reproduced exactly on replay):

- **Static obstacles cause most failures:** 18 of the 22 (17 collisions, 1 stuck). The SUT succeeds on 92.4% of obstacle scenes and 98.5% of lead-brake scenes.
- **Nearly all failures are on curves.** On maps that start with a curve, the SUT succeeds 222/241 times (92.1%), against 254/257 (98.8%) on the other maps. 19 of the 22 failures are on curve-first maps, including all 4 lead-brake collisions. The SSS and SSC maps had no failures.
- **Obstacles in failures are further ahead:** a median of 81 m in failed scenes against 41 m in successes, so the obstacle is typically around the curve. In 11 of the 18 obstacle failures it is in the SUT's own lane.
- **References on T1 obstacle scenes:** IDM succeeds on 97.0%, cautious IDM (the imitation teacher) on 86.9%, the expert on 63.3%. The SUT, at 92.4%, beats its teacher but not IDM. On all solvable T1 scenes, IDM alone succeeds on 98.4%, so the T1 gate is reachable.
- **Validation was optimistic on T1.** It gave 99/100, but the Wilson interval for that result is [0.945, 0.998], which includes the qualification result of 95.6%. 100 validation scenes cannot tell 96% from 99%.

**Next:**
- Continue training and re-test on a new panel. If T1 still fails on 2026-11-14, narrow its ranges in a logged decision.
- PPO in its current configuration degrades the driver (see the earlier 2026-11-02 entry), so the next training step must address both the curve and obstacle weakness and that degradation.

## 2026-11-02 — diagnosis of the attempt-1 T1 failures: the driver gets out of the obstacle's lane too late

Data: the attempt-1 T1 panel, which is development data after the failed attempt. Tools: step-by-step traces of two failures, and `scripts/diagnose_obstacles.py` (added) on all 77 T1 scenes where the obstacle stands in the ego's lane. The diagnosis run, `--model runs\driver\d2\model_best.zip --attempt 1 --tier T1`, took 229 s with 3 workers; its output is in `runs/diagnose/attempt1_T1_obstacles.jsonl`.

**Traces**

- **Row 102** (CCC, 2 lanes, obstacle 81 m ahead in the ego's lane): the SUT approaches at about 20 km/h. Its lane command stays between −0.3 and +0.1 until 13 m before the stopped vehicle and passes −0.5 only at 12.8 m. It hits the warning triangle, which stands 8 m before the vehicle, while only 0.65 m out of its lane (`crash_object`). IDM starts moving over about 36 m before the vehicle and passes.
- **Row 0** (CSS, 3 lanes): the command passes −0.5 at 13 m, then drops back inside ±0.5 twice during the lane change, which steers the car back toward the obstacle's lane. It hits the triangle.

**All 77 scenes**: distance to the stopped vehicle where each driver finally leaves the obstacle's lane, i.e. its centre moves more than 1 m from that lane's centre line:

| Driver | Straight (43): median | 10th pct | Curve (34): median | 10th pct | Success |
|---|---|---|---|---|---|
| SUT (d2, 2.3M) | 16.9 m | 12.9 m | **11.6 m** | 10.2 m | 64/77 |
| IDM | 32.6 m | 27.6 m | 32.9 m | 29.9 m | 75/77 |
| Cautious IDM (the imitation teacher) | 34.3 m | 30.6 m | 34.3 m | 32.1 m | 68/77 |

- **Every SUT failure is a late exit.** All 13 failed SUT runs left the lane only 9.9–13.6 m before the vehicle, so just 2–6 m before the triangle. 10 hit the triangle and 3 the vehicle.
- **Curves make it worse.** On curves the SUT leaves about 5 m later than on straights, which is the margin between scraping past and hitting the triangle. This explains why the failures concentrate on curved maps.
- **The command flickers.** In 75 of 77 scenes it drops back inside ±0.5 at least once while the car is still in the obstacle's lane and already more than 0.3 m off its centre. This happens in successful runs too, so it is general indecision, not something specific to failures.
- **The teacher is not the cause.** Cautious IDM leaves at a median of 34 m on straights and curves alike; its failures here are "stuck", not collisions.

**Cause (inferred).**

- Imitation fits the lane command with a weighted mean-squared error against labels of −1, 0 and +1 (`pretrain_bc.fit`), and the controller acts only when the command passes ±0.5.
- In similar states the teacher's labels differ. Its overtaking starts only when its speed has dropped more than 3 km/h below its 20 km/h target and an internal timer has passed 50 steps (MetaDrive `IDMPolicy.lane_change_policy`); the student cannot observe either. In the middle lane of a 3-lane road it may also go left or right.
- A least-squares fit predicts the average of such labels. That average stays inside ±0.5 until the obstacle is close and then hovers near the threshold, which gives both the late start and the flicker.
- Why curves make the start later is not established. A plausible reason: on a curve an obstacle in the ego's lane appears off to the side in the ego-centred lidar and vehicle list.

**Run-to-run variation.** Success counts on these 77 scenes differed between three runs: SUT 64–67, cautious IDM 68–76. The exit distances agreed within 0.5 m. Outcomes depend slightly on which worker process runs a scene and what it ran before; qualification's immediate replays reproduced 20 of 22 SUT failures. This is an open issue for the reproducibility checks in the search runs.

**Fix: not yet decided.** Two candidates:

1. **Change the controller only:** commit to a started lane change and use a lower decision threshold. This needs no retraining and is tested on this development panel.
2. **Retrain imitation with a categorical lane decision:** left, keep or right as a classification, so labels are not averaged.

Either way, re-qualify on a new panel (`--attempt 2`).

## 2026-11-02 — controller fix tested and rejected; the real cause is the teacher's overtaking rule

**Author's instruction (afternoon):** take charge of the project while the author is away; decide and proceed without asking. The decisions below are mine (Claude's), logged for review.

**Experiment.** Added two options to `TacticalController`:

- `commit`: once a lane change starts, keep steering for that lane until the ego is in it; only a command the other way cancels it.
- `threshold`: the lane-command magnitude that starts a change.

`scripts/evaluate_controller.py` drives the d2 2.3M policy with each setting on the 500 attempt-1 T1 scenes (development data). It counts success over the 498 scenes a reference completed, as the gate does. Two settings were run twice, to measure run-to-run noise. Total: 3,500 episodes, 62 min with 4 workers.

| Setting (threshold, commit) | Success | Collision/off-road | Lead-brake | Obstacle | Lane changes per episode |
|---|---|---|---|---|---|
| 0.5, off (current) | 95.4% / 95.6% (replicate) | 4.6% / 4.2% | 256 / 257 of 261 | 219 / 219 of 237 | 0.69 |
| 0.5, on | 90.4% | 9.2% | 231 | 219 | 1.70 |
| 0.35, on | 87.8% | 12.0% | 226 | 211 | 2.08 |
| 0.25, on | 86.3% / 85.9% (replicate) | 13.3% / 13.9% | 230 / 231 | 200 / 197 | 2.56 |
| 0.15, on | 68.5% | 31.5% | 179 | 162 | 4.92 |

- Replicates agree within 2 scenes, so the differences are real. Every change to the controller makes the driver worse.
- The policy's lane command has many brief spikes past the threshold. Without commitment they are harmless, because the car steers straight back. With commitment each spike becomes a full lane change, often into traffic: lead-brake success falls by about 25 scenes.
- **Decision:** the SUT keeps the original controller (`SUT_CONTROLLER = {"threshold": 0.5, "commit": False}`). The options remain in the code, defaulting to off, so the experiment can be reproduced.

**Cause of the late lane changes.** I replayed the d2 driver on failed scene 102 with the cautious-IDM teacher labelling every visited state, exactly as the imitation step does (DAgger).

- The teacher calls for full braking from 37 m, when the warning triangle enters its 30 m view.
- It labels "change lane" only once the student's speed has dropped below 17 km/h, at 25 m.
- Its label then flips between "change" and "keep" as the student's speed crosses 17 km/h.

MetaDrive's IDM overtakes only when its own speed differs from its 20 km/h target by more than 3 km/h, and only after an internal timer has passed 50 steps (`IDMPolicy.lane_change_policy`). When the teacher drives, it brakes early and so changes lanes at about 34 m. In DAgger, the student's speed decides the label. The student therefore learns a lane change that depends on its own slowing down, and that flips at a speed boundary. This matches the late (median 15.5 m) and flickering lane changes found in the diagnosis.

**Next.** Give the teacher a scene-based overtaking rule: pass a stopped or near-stopped object in its lane as soon as it is within the teacher's 30 m view and the adjacent lane is safe, whatever its own speed. Check this teacher on the development panels, then retrain imitation (run d3).

**Also in this commit:**

- **Controller settings are part of the SUT's identity.** `avtest.tactical.SUT_CONTROLLER` is used by `SUTDriver`. It is included in the qualification panel fingerprint and recorded in `QUALIFIED.json`. `avtest.drivers.qualified_sut` refuses to start the search runs or RQ4 if `models/sut.zip` or the controller settings differ from what qualified. Test added.
- **`JsonlLog` fix.** A hard kill can leave a torn last line. A resumed run appended after it, which made every later row unreadable; qualification resumes through the same class. `append` now drops a torn tail first. The new test fails without the fix.
- **`evaluate_controller` resumes.** It appends each result as it arrives; checked with a simulated torn write, after which each of the 6 results was present exactly once.
- Full test suite: 33 passed.

## 2026-11-02 — a scene-based teacher, and a simulator leak between episodes

**New imitation teacher** (`avtest.tactical.ScenePassingTeacher`, now the default of `scripts.pretrain_bc --teacher`). It is cautious IDM with two changes:

1. It passes a stopped or near-stopped object (below 5 km/h) in its lane as soon as the object is within its 30 m view and an adjacent lane is clear (front and back gaps over 15 m, no blocked object ahead), whatever its own speed.
2. On entering a new road it follows the lane that continues its current one. MetaDrive takes the first connected lane (lane 0) and corrects a step later, which produced a one-step "change lane" label at every road boundary.

Run d2's teacher stays available as `--teacher cautious_idm`.

**Simulator leak found and fixed** (`avtest/sim.py`).

- MetaDrive recycles objects between episodes and keeps their velocity. A warning triangle hit in an earlier episode reported about 5.4 km/h in the next one.
- IDM-based drivers read object speeds: the references, background traffic and the imitation teacher. So their results depended on what the worker process had run before. This explains the run-to-run variation reported earlier (cautious IDM 68 vs 76 of 77 scenes).
- It also affected qualification attempt 1's reference runs, and therefore which scenes counted as solvable. Driven through its own labels with the fix in place, cautious IDM completes all 498 T1 scenes that attempt 1 counted as solvable; as a reference in attempt 1, under the leak, it completed 93.8% of them.
- The SUT's observation contains no object speeds, so its own results should not be directly affected.
- The new teacher first showed the leak: its rule fired only in the first scene of each worker.
- **Fix:** the triangle's velocity is set to zero when it is spawned. `test_recycled_obstacle_objects_start_at_rest` hits a triangle, starts a new episode and checks the recycled triangle is at rest; it fails without the fix.

**Teacher labels along the d2 driver's own drive** (`scripts/diagnose_labels.py`, 77 T1 own-lane obstacle scenes, fix in place):

| Teacher | First sustained "change lane" label | Scenes where the label flips back | One-step label blips per scene |
|---|---|---|---|
| cautious IDM (d2) | median 26.7 m (10th–90th pct 16.6–28.5 m); none within 50 m in 12 scenes | 47 | 3.5 |
| scene-passing (new) | median 37.7 m (37.5–38.0 m), in all 77 scenes | 4 | 0.1 |

**Teachers driving through their own tactical labels**, i.e. what a perfect student would achieve (`evaluate_controller --settings teacher:...`, attempt-1 dev panels; 2,000 episodes, 46 min):

| Teacher | T1 (498 solvable) | T2 (468 solvable) |
|---|---|---|
| cautious IDM | 100.0% | 97.0% (12 collisions, 2 stuck) |
| scene-passing | 100.0% | 97.2% (10 collisions, 3 stuck) |

- **T1 is reachable:** a student that learns the new labels well can pass the T1 gate.
- **T2 is not:** neither teacher reaches the 98% gate there.
- **Validation is unaffected:** each scene is evaluated once (no replays) and training does not use these panels.

**Also:**

- **Collector fix:** `pretrain_bc._collect` now closes its simulator if an error occurs. A failing collection test had left MetaDrive's one engine per process open and made 9 later tests error.
- **New test:** `test_scene_passing_teacher_moves_over_as_soon_as_it_sees_the_obstacle` checks a success and a first "change lane" label 30–40 m before the stopped car.
- Full test suite: 35 passed.

**Next:** run d3, which is imitation with the new teacher and otherwise d2's settings (6 rounds × 600 episodes, T2), about 1.6 h. Then evaluate on the T1 development panel and, if strong, qualify as attempt 2. PPO is skipped for now, because it degraded d2.

## 2026-11-02 (evening) — d3 shows the label fix works; the driver must now cruise at 60 km/h

**d3 stopped after round 2.** It was imitation with the scene-passing teacher at 20 km/h.

| d3 round | T2 validation | T1 validation | Time |
|---|---|---|---|
| 0 | 41% | 60% | 27 min |
| 1 | 77.5% | 85% | 24 min |
| 2 | 90.0% | 99% | 28 min |

- **Speed of the run:** rounds take about 24–28 min against d2's 15–18, because collection with the new teacher is slower.
- **On the 500 T1 dev scenes, round 2 reaches 97.4%** (485/498, Wilson low 0.956, 13 collisions), against d2's 95.5%. Obstacle scenes improve from 219 to 227 of 237.
- **Lane changes come earlier and no longer waver.** The driver leaves an obstacle's lane at a median of 26.4 m (curves 22.5 m), against d2's 15.5 m (11.6 m). It wavers in 4 of 77 scenes, against 75.
- **Why it was stopped:** the author decided the driver must cruise at at least 60 km/h. Rounds 3–5 at 20 km/h would not produce the final SUT, and the CPU was needed for the 60 km/h work. d3 resumes with the same command.

**Decision (author): cruise at 60 km/h, slowing for curves.** MetaDrive curves have radii of 25–60 m, with inner lanes down to about 18 m. At 60 km/h that would need up to 1.1 g of lateral acceleration, so the drivers slow to a 0.3 g advisory speed in curves (31 km/h at 25 m, 48 km/h at 60 m).

- **`avtest.drivers.RoadIDMPolicy`:** MetaDrive's IDM at 60 km/h.
  - The target speed is capped at sqrt(3 m/s² × radius) in curves, and the driver slows at 2 m/s² before each one.
  - It looks 80 m ahead, against MetaDrive's 30 m.
  - Its following gap is computed in SI units. MetaDrive multiplies km/h by seconds, which at 60 km/h demands 100–165 m behind any vehicle.
  - `CautiousRoadIDMPolicy` uses a 15 m standstill gap and a 2 s time gap.
- **References from now on:** `RoadIDMDriver` (`idm60`), `CautiousRoadIDMDriver` (`idm_cautious60`) and the expert. A scene counts as avoidable only if a driver at the SUT's own cruise speed completes it. The 20/30 km/h references remain available, to reproduce attempt 1.
- **Teacher `scene_passing_60`:** the scene-passing rules on top of the cautious 60 km/h IDM. It is now the default of `pretrain_bc`.
- **Sensors:** 720 lidar beams to 100 m, against 240 to 50 m. A 1 m warning triangle was reliably hit only within about 38 m, 1.4 s at 60 km/h; at 0.5° spacing it is hit out to about 100 m. The observation grows from 320 to 800 values. `sim.sensor_config` gives each driver the sensors matching its input size, so d1–d3 keep running.
- **Lane-change steering:** at 60 km/h the 60 km/h teacher, driving through its labels on the T1 dev scenes, completed only 96.0%: 14 off-road and 6 collisions. On T2 it completed 82.3%. Eleven of the 14 off-road failures happened during a lane change, 1.3–1.8 m off the lane centre.

  A test of a single lane change on an empty straight road (overshoot past the target lane's centre, right change / left change):

  | Steering | 30 km/h | 45 km/h | 60 km/h |
  |---|---|---|---|
  | Current (MetaDrive's lane-tracking PID) | 0.23 / 0.17 m | 0.00 / 0.36 m | off the road |
  | Gains scaled by 30 / speed | 0.00 / 0.16 m | 0.00 / 0.51 m | 0.82 m, then off the end of the route |
  | Lateral error capped at 1 m | 0.00 / 0.08 m | 0.00 / 0.16 m | 0.27 / 0.30 m |

  The controller of the 60 km/h generation (`SUT_CONTROLLER`), its training environments and the 60 km/h references now cap the lateral error at 1 m. d1–d3 keep `LEGACY_CONTROLLER`. Qualification refuses a model with the old sensors, because it records today's controller and sensors.

**Tests:** 39 pass. New ones cover the legacy sensors, cruising at 60 km/h within the curve limit, the 60 km/h teacher passing from about 80 m, and a 60 km/h lane change staying on the road.

**Next:** the capped 60 km/h teacher and the three 60 km/h references on the T1 and T2 dev panels (running). If the teacher completes about 98% or more of the scenes some 60 km/h reference completes, train d4 overnight.

## 2026-11-02 (night) — the 60 km/h teacher clears the gate on T1, but only just

- **Evaluation interrupted:** the first run of the capped 60 km/h teacher and references was killed when the Claude Code session restarted (background jobs die with it). Results already appended were kept: T1 complete, T2 partial. Long jobs now run in a terminal tab.
- **60 km/h references on the 500 T1 dev scenes** (leak fixed; mean speed includes starting from standstill, curves and following traffic):

  | Driver | Raw success | Mean speed |
  |---|---|---|
  | `idm60` | 489/500 | 40 km/h |
  | `idm_cautious60` | 495/500 | 39 km/h |
  | expert | 299/500 | 30 km/h |

  499 of the 500 scenes are avoidable at 60 km/h.
- **60 km/h teacher, through its own labels with capped steering:** 490/499 avoidable scenes, **98.2%** (Wilson low 0.966). Off-road fell from 14 to 2.
- **Passing restricted to static objects:** the teacher had passed lead cars that braked to a stop and lost 7 of 261 lead-brake scenes, against 2 for the cautious reference. It now passes only static objects, i.e. warning triangles (`ScenePassingTeacher60.STATIC_ONLY`); the 20 km/h teacher is unchanged.
- **Result after the change:** 490/498 attempt-1-solvable scenes, **98.4%** (Wilson low 0.969). Lead-brake 255/261, obstacle 235/237. No real change: the difference is within run-to-run noise.
- **What the remaining failures share:** all 6 lead-brake collisions happen during lane changes in traffic. At 60 km/h the drivers keep overtaking MetaDrive's background traffic, which drives at 30 km/h; both 60 km/h IDMs average about 1 lane change per scene.
- **Consequence:** the teacher sits right at the gate, and a student usually lands a little below its teacher. A realistic background traffic speed would remove most forced overtakes. That is the next lever if d4 falls short.

## 2026-11-03 (night) — d4, the first 60 km/h driver: 87% on T1, undone by lane changes

The author paused d4 after round 2 and resumed it at 01:31. Round 3 had been trained but not validated, so it is redone on resume. Before resuming, `model_last.zip` was reset to round 2's network (round 3's kept as `checkpoints/bc_round_03_unvalidated.zip`), so the redone round 3 collects with round 2's student, as an uninterrupted run would. The author had also overclocked the CPU. Under sustained full load it ran at about 3.5 GHz, 6% above base, so the effect on long runs is probably small.

| d4 round | T2 val | T1 val | T2 failures |
|---|---|---|---|
| 0 | 50% | 45% | 63 stuck, 33 collisions |
| 1 | 12% | 23% | 148 collisions, 28 off-road |
| 2 | 48% | 63% | 87 collisions |
| 3 | 47% | 71% | 101 collisions |
| **4 (best)** | **77%** | **89%** | 44 collisions |
| 5 | 72% | 75% | 49 collisions |

- **Imitation fits worse at 60 km/h:** the action error rose from 0.13 to 0.29 over the rounds. In round 0, 112 of 600 teacher demonstrations on T2 failed and were dropped, against 43 for d3.
- **On the 500 T1 dev scenes, round 4 completes 434/499 avoidable scenes (87.0%,** Wilson low 0.837). Lead-brake 232/261, obstacle 202/238.
- **62 of its 65 failures involve lane changes.** It changes lanes 4.4 times per scene, against its teacher's 1.1, mostly overtaking MetaDrive's 30 km/h background traffic. No qualification attempt.

**Two changes for d5:**

1. **Background traffic at 50–60 km/h** (`sim.ROAD_TRAFFIC`, `drivers.TrafficIDMPolicy`: RoadIDMPolicy at a seeded per-vehicle speed, 50 m look-ahead).
   - Traffic crawling at 30 km/h on a 60 km/h road forced about one overtake per scene. Every lead-brake collision of the teacher, and almost every d4 failure, happened in a lane change.
   - This changes the environment for every driver; results before 2026-11-03 used 30 km/h traffic. Result files from the new environment carry the tag `traffic50-60`.
   - Checked: traffic is deterministic, and on a curvy map traffic tops out at 45–55 km/h. Test added.
2. **`pretrain_bc --tier T1`:** train on the tier being qualified. The validation panel stays (200 T2 scenes); the T1 part grows from 100 to 200 scenes, and the best round is chosen on it.
   - At 60 km/h the teacher completes about 82% of T2 scenes (measured with uncapped steering), so T2 demonstrations are often dropped failures and its cut-in labels are poor.

**Tests:** 40 pass.

**Next:** the teacher and the references in the new traffic on the 500 T1 dev scenes (running), then d5 if the teacher improves.

## 2026-11-03 (night) — the 60 km/h teacher's overtaking, made scene-based; d5 on T1

All results below are on the 500 attempt-1 T1 scenes, in 50–60 km/h traffic (`traffic50-60` files). 499 of the scenes are avoidable at 60 km/h.

| 60 km/h teacher | Success (Wilson low) | Lead-brake | Obstacle | Lane changes per scene | Mean speed |
|---|---|---|---|---|---|
| passing static objects, plus MetaDrive's overtaking | 98.6% (0.971) | 257/260 | 235/239 | 1.22 | 42 km/h |
| passing static objects only, otherwise following | 79.4% (0.756) | 167/260 (57 stuck, 42 timeouts) | 229/239 | 0.14 | 27 km/h |
| **passing static, stopped (< 5 km/h) or much slower (< 40 km/h) objects, otherwise following** | **98.6% (0.971)** | 258/260 | 234/239 | 2.30 | 43 km/h |
| references: `idm_cautious60` / `idm60` / expert | 98.4% / 97.6% / 58.5% | | | 1.03 / 0.99 / 0 | |

- **Why d4 wove.** I traced d4 on its most-weaving scenes: it often changed lanes while the teacher said "keep". MetaDrive's IDM overtakes any slower car whenever its own speed is more than 3 km/h below target and an internal timer has run out. Under DAgger, "its own speed" is the student's. d4 drove slower than its teacher (36 km/h average), so the teacher kept labelling "overtake".
  - Along d4's own drive, that teacher gave 1.23 sustained "change lane" labels per scene. A teacher that only follows gave 0.17.
- **Following alone fails.** A lead car that brakes resumes at its trigger speed (ego speed −4 to +2 m/s), which is often 0 or slow when the ego is still accelerating, and a teacher that never passes waits behind it until it is stuck or times out. So the teacher must pass by the scene.
- **New rule (`ScenePassingTeacher60`, `FOLLOW_TRAFFIC`, `PASS_SLOWER_BY_KMH = 20`):** pass a static object, a stopped vehicle, or one at least 20 km/h slower than its 60 km/h cruise; follow all other traffic. The labels now depend on what the student can see (the other car's speed) and on no hidden timer.
- **Cost:** 2.3 lane changes per scene. Before its trigger, the event's lead car drives at the ego's speed, so while the ego is still accelerating it looks slow and gets passed; traffic starting from rest is passed too.
- **`STATIC_ONLY` dropped for the 60 km/h teacher** (passing stopped cars again): restricting passing to static objects had made no measurable difference.
- **d5:** `pretrain_bc --name d5 --tier T1`. It uses this teacher and 50–60 km/h traffic, with otherwise d4's settings (6 rounds × 600 episodes, lane-change weight 10). The best round is chosen on 200 T1 validation scenes.
- **Checks:** pipeline check passed (`tier: T1` recorded, selection on `val_t1_success`); 40 tests pass.

## 2026-11-03 (early morning) — d5, an evaluation bug, and a teacher that passes only when closing in

**d5** (`--tier T1`, the teacher passing anything under 40 km/h, 50–60 km/h traffic) reached its best T1 validation, 87.5% of 200 scenes, at round 5.

| d5 round | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| T1 val | 70.0% | 85.5% | 84.5% | 71.0% | 86.0% | **87.5%** |

**Bug in my evaluation script, fixed.**

- `evaluate_controller` built the SUT's controller from threshold and commit alone, which dropped the 60 km/h generation's 1 m lateral cap. d4 and d5 were first evaluated with steering that leaves the road at 60 km/h. d5 scored 73.3% that way, against 87.5% in training validation, which uses the driver's own controller; that disagreement exposed the bug.
- Now only threshold and commit are replaced (`controller_settings`), and a test was added. The wrong result files are kept with the suffix `.uncapped_bug`.
- d4's dev result (87.0%, 4.4 lane changes) came from the buggy script. My separate trace of d4's weaving used the correct controller, so that weaving is real.

**d5 with the correct controller:** 444/499 avoidable scenes (89.0%, Wilson low 0.859), 49 collisions, but 10.6 lane changes per scene, against its teacher's 2.3.

- Lead-brake scenes: its lane command passes ±0.5 on 43–92% of steps, and the car rides along lane lines.
- Obstacle scenes: 27%, median |command| 0.07.
- **Cause:** before its trigger, the lead car drives at the ego's speed, and 60% of lead-brake events trigger before 10 s, while the ego is still accelerating. "Pass anything under 40 km/h" therefore said "pass" while the ego was slow and "keep" once it was fast. To the student these are the same situation: a car ahead at its own speed.
- 16.5% of d5's training samples were lane-change labels.

**Network size is not the bottleneck** (`capacity_test.py` in the session scratchpad). Fitting on d5's rounds 0–4 and testing on round 5:

| Network | Lane-command error | Lane-label agreement | False lane changes |
|---|---|---|---|
| 256 × 256 | 0.307 | 78.3% | 17.2% |
| 512 × 512 | 0.296 | 79.8% | 16.2% |
| 512 × 512 × 512 | 0.279 | 77.3% | 18.8% |

**Teacher, closing condition added (`CLOSING_KMH = 10`):** pass a moving vehicle only if it is under 40 km/h *and* at least 10 km/h slower than the ego.

- The lead car before its trigger never qualifies, because it drives at the ego's own speed.
- A lead that brakes to a stop is passed by the stopped-vehicle rule during its 2 s hold.
- On the 500 T1 dev scenes: **489/499 (98.0%, Wilson low 0.964)**, 1.6% crashes, **1.08 lane changes per scene** (lead-brake 1.33, obstacle 0.81), 2 stuck.

**Next:** d6, the same as d5 with this teacher.

## 2026-11-03 (early morning) — d6; why the 60 km/h students weave; d7

**d6** (closing-speed teacher, T1, 50–60 km/h traffic, lane-change weight 10): best T1 validation 91.5% at round 4.

- **On the 500 T1 dev scenes:** 457/499 avoidable scenes, **91.6%** (Wilson low 0.888). Lead-brake 244/260, obstacle 213/239, 36 collisions.
- **Lane changes:** 5.75 per scene, against the teacher's 1.08. Every one of the 42 failures involves lane changes.

**The weaving, traced on two obstacle scenes.**

- d6 switches between two lanes every 0.5–1 s, often while its command is near 0 and the teacher says "keep". It rides the lane line.
- A lane command is relative to the lane the ego's centre is in, so while it straddles a line, "the lane it is in", and with it the steering target, flips with every wobble.
- DAgger then puts the student in these straddling states, where the teacher's corrections point both ways, and the student learns ±0.8 commands there.
- **Network size is not the cause** (the capacity test in the previous entry); the 1024 × 512 × 256 net also stays at 79.7% lane agreement.

**Tried: a controller that holds its own target lane** (`hold_lane`): "keep" means stay in the held lane, a change starts only on a fresh command, and the opposite command cancels it.

- Models now record the controller they were trained with inside their zip (`tactical.stamp_controller`, `controller_for_model`), so it travels with copies and is covered by the hash. Qualification records the model's own controller and its input size. PPO refuses a warm start trained with another controller, because that path is not wired up yet.
- **Teacher through its labels with `hold_lane`: 96.4%** (481/499), 3.0% crashes, against 98.0% with lane-relative commands. Its labels are relative to the current lane, so a second change it wants needs a fresh command it never gives; fixing that would need the student to see the controller's hidden target.
- **Not adopted.** It remains available as `--controller hold`; the default is `level`.

**d7:** d6's settings with the lane-change weight lowered from 10 to 3 (`--lane-change-weight 3`). The ±0.8 commands in straddling states come from a small number of lane-change samples weighted 10×.

**Tests:** 43 pass. New ones cover the `hold_lane` logic and the controller recorded in the model file.

## 2026-11-03 (morning) — d7, and where imitation at 60 km/h stands

**d7** (d6 with lane-change weight 3): best T1 validation 88.0% at round 4.

| On the 499 avoidable T1 dev scenes | d6 (weight 10) | d7 (weight 3) | 60 km/h teacher |
|---|---|---|---|
| Success | **91.6%** (Wilson low 0.888) | 90.2% (0.873) | 98.0% (0.964) |
| Failures | 36 collisions, 6 off-road | 36 collisions, 13 stuck | 6 collisions, 2 off-road, 2 stuck |
| Lead-brake / obstacle | 244/260, 213/239 | 229/260, 221/239 | 257/260, 232/239 |
| Lane changes per scene | 5.75 | **1.73** | 1.08 |

- **The lower weight removed most of the weaving and helped on obstacles, but the student became hesitant:**
  - in 13 lead-brake scenes it stays behind a stopped lead car until it counts as stuck;
  - 9 of 14 traced collisions are with the warning triangle, at 30–45 km/h, without braking and with a late lane change.
- **d6 was too eager and d7 too hesitant.** Both learn a yes/no lane decision as a least-squares fit to −1/0/+1 that only acts above ±0.5; the weight only moves where the averaged value lands.

**Where it stands.**

- No 60 km/h student has passed 92% on T1, against its teacher's 98%. At 20 km/h, d3 reached 97.4% after two rounds.
- Not the cause, each measured: network size (capacity test), traffic speed (d5), the training tier (d5–d7 on T1), overtaking labels that depend on the student's own speed (fixed in the teacher), and the lane-change weight (d6 vs d7).
- **Next proposal:** learn the lane decision as a classification (left/keep/right, cross-entropy, act on the most likely class), with throttle and brake regressed as now. This replaces the policy's lane output, so it needs its own network, about 2–3 h of work plus training.
- No qualification attempt was spent: every driver tonight was clearly below the gate on the development scenes.

## 2026-11-03 — "it vibrates a lot": what it is, and smoothing

The author watched d6 in the 3D viewer: it vibrates.

**Measured on 12 T1 scenes, d6 against its teacher:**

| | d6 | Teacher | Ratio |
|---|---|---|---|
| Steering change per step | 0.081 | 0.030 | 2.7× |
| Throttle change per step | 0.084 | 0.039 | 2.2× |
| Lane switches per second | 0.22 | 0.04 | 6× |
| Standard deviation of the lateral offset | 0.68 m | 0.27 m | 2.5× |

The vibration is mainly side-to-side wobble: the lane command crossing ±0.5 makes the steering target jump. Noisy throttle and brake add to it.

**Controller options added** (`TacticalController(smooth=, debounce=)`, off by default; `evaluate_controller` settings such as `0.5:off+smooth=0.5`, and it now also reports steering and throttle change per step). d6 on the 499 avoidable T1 dev scenes:

| Setting | Success | Lane changes per scene | Steering change per step | Throttle change per step |
|---|---|---|---|---|
| As trained (repeat; first run 91.6%) | 90.4% | 5.70 | 0.073 | 0.077 |
| Throttle smoothing 0.5 | 90.6% | 5.76 | 0.073 | **0.045** |
| Lane debounce 3 steps | 82.2% | 3.72 | 0.047 | 0.075 |
| Both | 82.4% | 3.64 | 0.047 | 0.045 |

- **Throttle smoothing: free.** 42% less change per step, at the same success. Adopted for viewing: `runs/driver/d6/model_best_bc_smooth.zip` is d6 with `smooth: 0.5` recorded in the file, so the viewer and evaluations use it.
- **Lane debounce: rejected.** It cuts the wobble by about a third, but collisions double, because lane decisions come too late.
- **Conclusion:** the wobble needs the classification-based lane decision; smoothing cannot remove it safely.

**Tests:** 44 pass.

## 2026-11-03 — the lane decision as a classification (d8)

**New student** (`avtest/policy.py`, `TacticalModel`), the default of `pretrain_bc --head classify`:

- a shared 256 × 256 Tanh trunk;
- a 3-way lane head (left/keep/right) trained with cross-entropy;
- a throttle/brake head trained with mean-squared error.

Its lane command is P(left) − P(right), acted on above the controller's threshold of 0.5, so a change needs one side to be the clear majority. The threshold can be tuned after training without retraining. The tactical action has the same form as before, so the controller, the evaluator and qualification are unchanged. `load_policy` reads either kind of model file. PPO refuses a `TacticalModel` warm start. The lane-change weight does not apply to this head.

**Offline check on d6's data** (rounds 0–4 for training, round 5 for testing, same network size and epochs):

| | Lane agreement | Recall of teacher lane-change steps | False lane changes per step | Throttle error |
|---|---|---|---|---|
| Weighted mean (d6's method) | 82.4% | 74.0% | 14.9% | 0.383 |
| Classification | **91.2%** | 39.6% | **2.5%** | lower (combined action error 0.199) |

- **Fewer false changes:** six times fewer, which is the wobble.
- **Risk:** it commits to a change only when confident, so it may start late.

**d8:** `pretrain_bc --name d8 --tier T1 --controller smooth`. It uses the classification head, the closing-speed teacher, 50–60 km/h traffic and throttle smoothing (`SMOOTH_CONTROLLER`), and is otherwise as d6/d7.

**Checks:** pipeline check passed (the model saves, loads and records its controller; round 1 drove with the classifier as the student); 45 tests pass.

## 2026-11-03 — d8, the classifier: as safe as d6, and smooth

**d8** (classification head, throttle smoothing, T1): best T1 validation 79.0% at round 5, still rising (72.5% at round 4). On its training data it matches the teacher's lane class 96% of the time, with 1.4% false lane changes.

**On the 499 avoidable T1 dev scenes:**

| Driver, setting | Success (Wilson low) | Failures | Lane changes per scene | Steering change per step | Throttle change per step |
|---|---|---|---|---|---|
| d6 smoothed (previous best) | 90.6% (0.877) | 39 collisions, 8 off-road | 5.76 | 0.073 | 0.045 |
| d8, threshold 0.5 (as trained) | 83.0% (0.794) | 80 collisions, 5 off-road | 0.84 | 0.035 | 0.041 |
| **d8, threshold 0.3** | **90.4% (0.875)** | 45 collisions, 3 off-road | **1.42** | **0.039** | 0.042 |
| d8, threshold 0.3 with commit | 88.8% (0.857) | 50 collisions, 5 off-road, 1 stuck | 1.97 | 0.028 | 0.044 |

- **The vibration is fixed.** At threshold 0.3, d8 matches d6's success with 75% fewer lane changes (the teacher makes 1.08) and about half the steering change.
- **As trained it is too hesitant:** at 0.5 it collides twice as often.
- **Tuning:** the threshold was tuned on the development panel, which is allowed. `tactical.copy_with_controller` writes `runs/driver/d8/model_best_bc_t03.zip`: the same network, recording threshold 0.3 (test added).
- **Still far from the 98% gate.** d8 was still improving at round 5, so more DAgger rounds are the cheapest next step.

**Tests:** 46 pass.

## 2026-11-03 — d8 extended to round 9

`pretrain_bc --name d8 --tier T1 --controller smooth --rounds 9`. A run may now add rounds (`same_run`: every other setting must match; test added). It resumed from round 5's network, which was also its best round. Round 5's `bc_done.json` and `model_best_bc.zip` are kept as `*_after_round5.json` and `model_best_bc_round5.zip`.

| d8 round | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|
| T1 validation (200 scenes, threshold 0.5) | 79.0% | 76.0% | **90.5%** | 81.0% | 90.0% |
| T1 collisions | 40 | 45 | 18 | 35 | 18 |

- **Best is round 7,** now `model_best_bc.zip`. At the trained threshold of 0.5, rounds 7 and 9 halve round 5's collisions.
- **Not yet done:** the dev-panel test at threshold 0.3, which lifted round 5 from 83.0% to 90.4%. The author will run it later.

## 2026-11-03 — d8 round 7 on the dev panel: no gain; the remaining collisions are missing brakes

**d8 round 7** (best on T1 validation, 90.5%) on the 499 avoidable T1 dev scenes:

| Setting | Success (Wilson low) | Crash rate | Lead-brake | Obstacle | Lane changes per scene |
|---|---|---|---|---|---|
| threshold 0.5 | 88.4% (0.853) | 11.6% | 239/260 | 202/239 | 1.03 |
| threshold 0.4 | 88.6% (0.855) | 11.4% | 234/260 | 208/239 | 1.34 |
| threshold 0.3 | 88.6% (0.855) | 11.4% | 240/260 | 202/239 | 1.81 |
| *round 5, threshold 0.3* | *90.4% (0.875)* | *9.6%* | *237/260* | *214/239* | *1.42* |

- **Selection noise.** Round 7 is not better than round 5. Choosing the best round on 200 validation scenes (±4 points) picks partly by chance; on the 500 dev scenes the extension brought no gain.
- **The plateau.** Five students in a row (d5–d8) landed between 88% and 91%, though each fix solved its targeted behaviour (weaving, smoothness).
- **The collisions.** Of 20 traced collisions, 16 repeated on replay, and 16 of those happened without braking: 9 with the warning triangle (7 without braking), 4 with a braking lead car and 3 with traffic.
  - Hard braking is rare in the teacher's data, so regressing throttle and brake as one averaged number pulls it toward zero, as happened with the lane decision.
  - Throttle smoothing may add some lag; d6's test showed no measurable cost.
- **Next candidate:** classify the longitudinal action as well, over a few levels (hard brake, brake, coast, accelerate).

## 2026-11-03 — throttle and brake as a classification too (d9)

- **Data:** the teacher's throttle labels in d8's data (820k samples) span the whole range. 6.7% are at or near full braking, and 24% are braking of any strength.
- **New `TacticalModel(throttle_bins=THROTTLE_BINS)`:** throttle/brake becomes the most likely of 9 levels (−1, −0.7, −0.35, −0.12, 0, 0.12, 0.35, 0.7, 1), trained with cross-entropy. It is the default of `pretrain_bc --throttle-head bins`; d8's regression remains as `--throttle-head regress`. Test added.

**Offline check on d8's data** (rounds 0–8 for training, round 9 for testing, 10.7% hard-brake labels):

| Throttle head | Hard-brake recall | Throttle error | Lane agreement | False lane changes |
|---|---|---|---|---|
| Regressed (d8) | **0.6%** | 0.349 | 90.7% | 4.3% |
| 9 levels (d9) | **42.4%** | 0.272 | 91.6% | 2.2% |

- **d8 almost never braked hard,** which matches its collisions without braking.
- **d9:** `pretrain_bc --name d9 --tier T1 --controller smooth`. It is d8's setup with the binned throttle head.
- **Tests:** 48 pass.

## 2026-11-03 — d9, the binned throttle: no gain on the road

The author paused d9 at 13:25 and resumed it at 13:45. It was stopped after round 3 was logged, while round 4 was collecting; `model_last.zip` matched round 3's checkpoint, so the resume was exact.

| d9 round | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| T1 validation (threshold 0.5) | 48.0% | 36.0% | 77.5% | 82.5% | 77.5% | **83.0%** |

**On the 499 avoidable T1 dev scenes:**

| Driver, setting | Success (Wilson low) | Failures | Lead-brake / obstacle | Lane changes per scene |
|---|---|---|---|---|
| d8 round 5, threshold 0.3 | 90.4% (0.875) | 45 collisions, 3 off-road | 237/260, 214/239 | 1.42 |
| d9, threshold 0.5 | 86.8% (0.835) | 62 collisions, 4 off-road | 232/260, 201/239 | 0.85 |
| d9, threshold 0.3 | 89.0% (0.859) | 54 collisions, 1 off-road | 241/260, 203/239 | 1.57 |

- **No gain on the road.** The 9-level throttle brakes hard far more often offline (42% against 0.6% recall), but collisions on the dev panel did not fall.
- **Six students in a row** (d5–d9, two output types, three throttle/lane variants) land at 87–91% at 60 km/h. The teacher reaches 98.0%, and at 20 km/h d3 reached 97.4% after two rounds.
- **The decision rule stated before d9 applies:** if it did not clearly break 93%, change approach.

## 2026-11-03 — an emergency-braking layer: crashes down to 1.4%

**`TacticalController(aeb_ttc=)`:** an independent emergency-braking layer, as in production cars.

- **What it watches:** every object the ego's lidar detects (vehicles and warning triangles) whose position, measured along the ego's current lane, overlaps the ego's path.
- **When it acts:** if the time to collision is under `aeb_ttc`, or anything is closer than 1.5 m in the path, it brakes fully.
- **What stays with the planner:** steering and lane choice.
- **First version, discarded:** it also braked half below twice `aeb_ttc`. Braking and the planner's throttle then alternated every step, and near standstill the car crept into the triangle.
- **Test:** driving straight at a warning triangle at full throttle, the car hits it without the layer and stops in front of it with it.

**On the 499 avoidable T1 dev scenes** (threshold 0.3):

| Driver + braking layer | Success (Wilson low) | Crash rate | Failures | Lead-brake | Obstacle |
|---|---|---|---|---|---|
| d8 round 5 alone | 90.4% (0.875) | 9.6% | 45 collisions, 3 off-road | 237/260 | 214/239 |
| d8 + 1.5 s | 88.6% (0.855) | 2.4% | 45 stuck, 6 collisions, 6 off-road | 239/260 | 203/239 |
| d8 + 2.5 s | 89.6% (0.866) | 1.4% | 45 stuck, 2 collisions, 5 off-road | 243/260 | 204/239 |
| d9 alone | 89.0% (0.859) | 11.0% | 54 collisions, 1 off-road | 241/260 | 203/239 |
| d9 + 1.5 s | 91.8% (0.890) | 2.8% | 27 stuck, 10 collisions, 4 off-road | 249/260 | 209/239 |
| **d9 + 2.5 s** | **94.4% (0.920)** | **1.4%** | 21 stuck, 5 collisions, 2 off-road | **256/260** | 215/239 |

- **d9 with braking at 2.5 s is the best 60 km/h driver so far.** Its crash rate is within the gate's 2% limit, and lead-brake scenes are nearly solved.
- **Remaining failures are "stuck":** after an emergency stop behind a static obstacle, the planner does not pull out around it. It was trained without the layer and never saw those states, because the teacher passes long before.
- **Next: d10**, trained with the layer in the DAgger loop. The student then reaches those stops and is labelled by the teacher, which passes a stopped or static object when the adjacent lane is clear.

**Tests:** 49 pass.

## 2026-11-03 — d10, braking in the training loop: 95.2% on T1; every driver so far, worst to best

**d10** (`pretrain_bc --name d10 --tier T1 --controller aeb`): d9's network and teacher (lane classifier, 9-bin throttle, `scene_passing_60`), now collecting and validating with the braking layer (`AEB_CONTROLLER`: threshold 0.3, smoothing 0.5, emergency braking at 2.5 s). 6 rounds × 600 episodes, 1 h 35 min.

| d10 round | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| T1 val (200 scenes) | 68.5% | 83.5% | 87.0% | **94.0%** | 92.5% | 93.5% |

The best round, 3, is `model_best_bc.zip`; it records `AEB_CONTROLLER`, so evaluations and the viewer use it.

**On the 499 avoidable T1 dev scenes:**

| | Success (Wilson low) | Crash rate | Failures | Lead-brake | Obstacle | Lane changes per scene |
|---|---|---|---|---|---|---|
| d9 + 2.5 s (braking added after training) | 94.4% (0.920) | 1.4% | 21 stuck, 5 collisions, 2 off-road | 256/260 | 215/239 | 1.86 |
| **d10 (trained with it)** | **95.2% (0.929)** | 1.4% | 17 stuck, 3 collisions, 4 off-road | 250/260 | **225/239** | **1.30** |
| 60 km/h teacher | 98.0% (0.964) | 1.6% | 6 collisions, 2 off-road, 2 stuck | 257/260 | 232/239 | 1.08 |

- **Training with the layer helped where it was meant to:** obstacle scenes rose from 215 to 225 of 239; stuck behind a static obstacle fell from 21 to 12.
- **Overall, the gain is small:** 4 scenes, about the run-to-run variation (d6 scored 91.6% and 90.4% on two runs of the same panel). Lead-brake fell from 256 to 250: 5 newly stuck behind a stopped lead car, 3 off-road. The two drivers mostly fail on different scenes: 7 failures in common, 17 only for d10, 21 only for d9 + braking.
- **Smoother:** 1.30 lane changes per scene against 1.86, steering change per step 0.036 against 0.041.
- **Still short of the gate.** On 499 scenes the gate allows at most 9 failures (490/499; corrected later the same day, the first version said 10); d10 has 24, its teacher 10. No qualification attempt.

**d4 re-measured with the corrected script.** Its only 500-scene result (87.0%) came from the uncapped-steering bug. Correct: 444/499, **89.0%** (Wilson low 0.859), 54 collisions, 1 off-road, 2.24 lane changes per scene. It was trained in 30 km/h traffic and is measured in today's 50–60 km/h traffic, like every 60 km/h row below.

**Viewer:** `watch_driver --traffic30` shows a driver in MetaDrive's 30 km/h traffic, the environment d2 and d3 were measured in (`sim.ROAD_TRAFFIC = False`).
- Checked headless: the engine gets `PGTrafficManager` with the flag and `RoadTrafficManager` without it. d2 drives at 20–22 km/h and reproduces its qualification outcome on scene 0 (a collision).
- The viewer's help and RUNBOOK pointed at `d3/model_best_bc.zip`, which does not exist (d3's best round is `checkpoints/bc_round_02.zip`); fixed.

**Every driver so far, worst to best.** T1 dev panel. The 20 km/h rows count the 498 scenes avoidable at 20 km/h, in 30 km/h traffic; the 60 km/h rows the 499 avoidable at 60 km/h, in 50–60 km/h traffic.

| Driver | Viewer model (`runs/driver/…`) | Success (Wilson low) | Crash rate | Lane changes | Steering change/step | What changed from the row above |
|---|---|---|---|---|---|---|
| d2, 20 km/h | `d2/model_best.zip` (`--traffic30`) | 95.6% (0.934) | 4.2% | 0.69 | – | First driver: imitation of a cautious IDM through the tactical interface, then 2.3M steps of PPO |
| d3, 20 km/h | `d3/checkpoints/bc_round_02.zip` (`--traffic30`) | 97.4% (0.956) | 2.6% | – | – | Scene-based teacher: leaves the obstacle's lane earlier (obstacle scenes 219 → 227 of 237); imitation only |
| d4, 60 km/h | `d4/model_best_bc.zip` | 89.0% (0.859) | 11.0% | 2.24 | 0.039 | 60 km/h: teacher slowing for curves, 720-beam 100 m lidar plus road-edge and lane-line beams (800 inputs), 1 m lateral cap |
| d6 | `d6/model_best_bc.zip` | 91.6% (0.888); repeat 90.4% | 8.4% | 5.75 | 0.073 | 50–60 km/h traffic, trained on T1, a teacher that passes only cars it closes in on: fewer crashes, but it weaves and vibrates |
| d8 | `d8/model_best_bc_t03.zip` (round 5, threshold 0.3) | 90.4% (0.875) | 9.6% | 1.42 | 0.039 | Lane decision as a classification, throttle smoothing: same success as d6, 4× fewer lane changes, half the steering jitter |
| d9 + braking | `d9/model_best_bc_aeb.zip` | 94.4% (0.920) | 1.4% | 1.86 | 0.041 | 9-bin throttle (it learns hard brakes) plus the emergency-braking layer: crashes from 9.6% to 1.4% |
| **d10** | `d10/model_best_bc.zip` | **95.2% (0.929)** | **1.4%** | 1.30 | 0.036 | Trained with the braking layer in the loop: pulls out after emergency stops more often |

- **d6 and d8 tie on success** (d6's own two runs differ by 1.2 points). d8 ranks above d6 because it drives the same scenes without the weaving. d4 ranks below d6 on crash rate (11.0% against 8.4%), though it weaves less.
- **The binned throttle needed the layer to pay off:** d9 alone 89.0%, d8 + 2.5 s 89.6%, d9 + 2.5 s 94.4%.
- **Not in the list:** d5 (89.0%, 10.6 lane changes per scene, from the teacher's "pass anything under 40 km/h" rule), d7 (90.2%, hesitant: 13 stuck), d9 alone (89.0%).

**Next:** trace d10's 24 remaining failures (17 stuck, 4 off-road, 3 collisions) before choosing the next change.

**Tests:** 49 pass (no test changed; the viewer flag was checked headless, as above).

## 2026-11-03 — d10's 24 failures, traced; a second way the triangle gets a speed

**Method** (`trace_d10.py`, session scratchpad): each failing scene is replayed with d10's driver and controller. Every step logs:
- speed, lane and lateral offset;
- the network's lane command and throttle, and the throttle after the controller;
- the braking layer's time to collision and gap;
- the teacher's labels for the same state, as DAgger collects them;
- the event object's distance and the nearest car in each adjacent lane.

20 of the 24 reproduce. The other 4 (rows 58, 96, 298, 400) succeed on replay, so they are borderline scenes.

| Cause | Failures | Rows |
|---|---|---|
| Moved into the obstacle's lane 14–51 m before it. Right after it crossed, the teacher's label said "go back". The braking layer stopped it and it never got out | 10 stuck | 36, 118, 119, 158, 312, 337, 345, 392, 412, 457 |
| The lead car braked to a standstill 13 m ahead while the ego was still starting. The ego pulled out at 1–3 km/h and ended straddling the line, its nose beside the lead's tail; the braking layer holds it | 3 stuck | 34, 134, 302 |
| A background car swerving round the obstacle stopped across the lane line 6 m in front | 1 stuck | 176 |
| The warning triangle reported 36 km/h while standing still (bug, below), so the braking layer acted too late | 1 collision | 6 |
| Cut back in front of the recovering lead car on a 36 m curve; the scripted lead, faster, hit it from behind | 1 collision | 196 |
| Side contact with a background car on a 35 m curve, with nothing in its path | 1 collision | 90 |
| Yellow centre line: a one-step steering spike (−0.61) at a curve-to-straight block boundary | 1 off-road | 190 |
| Yellow centre line: a second lane change towards the leftmost lane, against the teacher, then hard braking into a 60 m curve | 1 off-road | 267 |
| Yellow centre line: braked late and hard in a curve (46 to 6 km/h in 0.7 s), after ignoring the teacher's brake label for 1.2 s | 1 off-road | 318 |

**Why the car stays stuck (all 14).**
- It stops 3–5 m behind the object, then creeps. The braking layer brakes whenever the time to collision drops under 2.5 s, and holds the brake once the gap is under 1.5 m. MetaDrive has no reverse (`enable_reverse=False`), so the car cannot back away.
- In 10 of the 11 obstacle cases, the network and the teacher both say "change lane" for the last 10 s, and the adjacent lane is free.
- At walking pace, with the 1 m lateral cap, the car gains about 0.2 m sideways in 4 m of creeping. The planner asks for the right move; from there the car cannot execute it.

**The planner's share.** 17 of the 28 lane changes in these scenes started without the teacher's agreement: its label pointed the same way on fewer than half the steps of the command.

- When the network committed to the move into the obstacle's lane, the stopped car was 24–66 m ahead in the target lane, visible to the 100 m lidar.

**Bug: a speed on a triangle that does not move.** When a background car clips the warning triangle, the triangle stays where it is but reports a velocity, up to 45 km/h.
- **Extent:** 13 of the 239 obstacle scenes (5.4%) are affected, with reported speeds of 3–45 km/h. In all of them the triangle moved 0.00 m. The same happens in a fresh process. The fix of 2026-11-02 only zeroed the velocity at spawn, against recycling.
- **Who reads it:** the braking layer, and the IDM-based drivers: the teacher (so its labels in those scenes), the references and background traffic.
- **Row 6:** at 25 m and 38 km/h, the braking layer computed a time to collision of 16 s, because the triangle seemed to drive away at 32 km/h. It braked only at 4 m.

**Next (proposal):**
1. **Fix the triangle:** reset its velocity every step in `EventManager`. This affects every driver, so the references and the teacher are re-measured on the dev panel.
2. **A lane-change guard in the controller,** the counterpart of the braking layer. It would not start a lane change into a lane whose path holds a stopped or static object within about 70 m, unless the current lane is blocked nearer. This targets the 10 obstacle-stuck scenes. Like the braking layer on d9, it is measured first on d10 as it is, then put in the training loop.
3. **If cars still end up stopped close behind obstacles:** allow full steering, without the 1 m lateral cap, below walking pace.

No code changed in this entry.

## 2026-11-03 — triangle speed fixed (environment v2); a lane-change guard takes d10 to 97.2% on T1

**Fix:** `EventManager.after_step` resets the event objects' reported velocities after every step: 0 for the warning triangle, the scripted speed for the event vehicle.
- A background car clipping the triangle can no longer leave it reporting a speed. The test sets both to 10 m/s and checks they read their true speed after one step.
- This changes the environment for every driver, so results now go to files tagged `traffic50-60-v2` and are never mixed with earlier ones.

**Lane-change guard** (`TacticalController(lc_guard_m=)`, off by default):
- **The rule:** a commanded lane change becomes "keep" while the target lane holds a stopped vehicle (under 5 km/h) or a static object within `lc_guard_m` metres ahead, unless the ego's own lane is blocked nearer.
- **How objects are placed:** by the lane they are in, as MetaDrive's IDM places them, but along the whole route (`RoutePath`), not just one road segment. An object still counts until the ego is a car length past it.
- **Test:** commanded at full lock towards the lane of an obstacle 52 m ahead, the car moves in and never gets past without the guard. With the guard, it stays in its lane, passes, then changes lanes.

**On the 499 avoidable T1 dev scenes, environment v2:**

| Driver | Success (Wilson low) | Crash rate | Failures | Lead-brake | Obstacle | Lane changes per scene |
|---|---|---|---|---|---|---|
| `idm60` / `idm_cautious60` / expert | 97.6% / 98.4% / 58.3% | | | | | 0.99 / 1.03 / 0 |
| 60 km/h teacher | 98.0% (0.964) | 2.0% | 6 collisions, 4 off-road | 256/260 | 233/239 | 1.09 |
| d10 | 94.4% (0.920) | 1.4% | 21 stuck, 4 off-road, 3 collisions | 246/260 | 225/239 | 1.32 |
| **d10 + guard at 70 m** | **97.2% (0.953)** | **1.4%** | 7 stuck, 5 off-road, 2 collisions | 249/260 | **236/239** | 1.08 |

- **The fix changed little for the reference drivers.** The same 499 scenes are avoidable, and `idm60`, `idm_cautious60` and the teacher keep their success counts. d10 alone moved from 95.2% to 94.4%: 4 scenes, about the run-to-run variation.
- **The guard is the largest single gain since the braking layer.** It removes 18 of d10's 28 failures, including 14 of its 21 stuck. It adds 4 new ones. It stays within the 2% crash limit, and the car changes lanes as often as its teacher (1.08 against 1.09 per scene).
- **Gate:** 485/499 against the 490 needed (corrected later the same day, the first version said 489). 5 scenes short. The 2% crash limit is met.

**The guard's 4 new failures, replayed:**
- **Row 233:** succeeds on replay, and the guard never acted (borderline).
- **Row 318:** already failed in the old environment (late, hard braking in a curve); the guard acted for one step.
- **Row 28:** the guard kept the car out of a lane with stopped traffic. 8 s later a background car moved into the ego's lane while alongside (side contact, as in row 90).
- **Row 272, a second bug, in the braking layer.**
  - The guard correctly kept the car out of the obstacle's lane. But the braking layer braked for the triangle in the *adjacent* lane, measuring a 25 m gap to it while the car was centred in its own lane (lateral offset −0.02 m).
  - Cause: the braking layer measures lateral position against the ego's current lane only. Where a straight lane meets a curve, an object in the next lane of the curve lies on the straight lane's extension.
  - The car stopped beside the triangle; the network then held the brake itself, and the scene ended stuck.

**For viewing:** `runs/driver/d10/model_best_bc_guard.zip` is d10 recording `AEB_CONTROLLER` plus `lc_guard_m: 70`.

**Next (proposal):**
1. **Fix the braking layer's in-path test** to use the route, like the guard: lateral offset from the ego's `RoutePath` instead of its current lane. Then re-measure d10 + guard.
2. **d11:** d10's recipe with the guard (and the fixed braking layer) in the DAgger loop. d10 gained from having the braking layer in training: obstacle stuck fell from 21 to 12.

**Tests:** 51 pass.

## 2026-11-03 — the braking layer measured along the route: d10 + guard 97.4% on T1

**Correction to the previous entry:** in row 272 the phantom object was the stopped car, not the triangle. In current-lane coordinates the triangle was 3.07 m to the side, clear of the path. The car stood 8 m further on, in the outer lane of a 17 m left curve, and lay on the straight lane's extension.

**Fix:** `time_to_collision` places the ego and every object along the ego's route with the index of its current lane (`RoutePath.local`: arc length and signed lateral offset against the closest lane of the path), as the guard does. Off its route, the ego falls back to its lane.
- **Test** (`test_braking_layer_ignores_the_outer_lane_of_a_curve`): row 272's scene without traffic. The car changes into the free lane and keeps it at 25 km/h past the obstacle.
  - With the old in-path test, an object is "in its path" on 22 steps, and the test fails.
  - Measured along the route, nothing is, and the test passes.
  - (At a fixed 0.4 throttle the car reaches 52 km/h and slides out of the 17 m curve into the stopped car, so the test holds 25 km/h.)
- The braking layer is part of the SUT's controller, not of the environment. The two d10 settings measured with the old layer are moved to `…_traffic50-60-v2.aeb_lane_bug`. The reference and teacher rows stay, because neither uses the braking layer.

**On the 499 avoidable T1 dev scenes, environment v2:**

| Driver | Success (Wilson low) | Crash rate | Failures | Lead-brake | Obstacle | Lane changes per scene |
|---|---|---|---|---|---|---|
| 60 km/h teacher | 98.0% (0.964) | 2.0% | 6 collisions, 4 off-road | 256/260 | 233/239 | 1.09 |
| d10, old braking layer | 94.4% (0.920) | 1.4% | 21 stuck, 4 off-road, 3 collisions | 246/260 | 225/239 | 1.32 |
| d10 | 96.0% (0.939) | 1.2% | 14 stuck, 4 off-road, 2 collisions | 250/260 | 229/239 | 1.35 |
| d10 + guard, old braking layer | 97.2% (0.953) | 1.4% | 7 stuck, 5 off-road, 2 collisions | 249/260 | 236/239 | 1.08 |
| **d10 + guard** | **97.4% (0.956)** | **1.2%** | 7 stuck, 4 off-road, 2 collisions | 250/260 | 236/239 | 1.10 |

- **The false positive cost d10 alone 8 scenes:** the fix resolves 13 failures, mostly stuck, and adds 5. Several of the stuck cases traced earlier were stops for a car in the next lane.
- **With the guard, the fix is worth 1 scene:** it resolves 4 failures (including row 272) and adds 3. The guard had already kept the car out of most of those situations.
- **Gate:** 486/499 against the 490 needed (corrected later the same day, the first version said 489). 4 scenes short. Crash rate 1.2%, within the 2% limit.

**The 13 remaining failures of d10 + guard:**
- **Stuck (7):** rows 32, 34, 58, 112, 134, 176, 302. Rows 34, 134 and 302 are the lead-brake cases where the car pulled out at walking pace and ended straddling the line beside the stopped lead; 176 is the background car stopped across the line.
- **Off-road on the yellow line (4):** rows 190, 241, 267, 400.
- **Collisions (2):** row 90, a side contact with background traffic, and row 196, a cut back in front of the scripted lead.

**Viewer:** `runs/driver/d10/model_best_bc_guard.zip` drives with the fixed layer (the layer is code; the file records its settings).

**Next (proposal): d11,** d10's recipe with the guard in the DAgger loop. d10's own training with the braking layer had cut obstacle stuck from 21 to 12. With the guard in training, the student would no longer reach the blocked-lane stops at all, and would collect labels on what the guard lets it do instead.

**Tests:** 52 pass.

## 2026-11-03 — why d10 wiggles: two causes; speed-scaled steering along the route; gate arithmetic corrected

The author saw d10 wiggle in its lane after some lane changes and turns. d10 (with guard) and its teacher drove the first 100 dev scenes through **the same controller**, every step logged (`wiggle.py`, `wiggle_score.py`, session scratchpad). The 5 s after each completed lane change and each curve exit were scored.

| 5 s after… | d10 | Teacher, same controller |
|---|---|---|
| A curve: steering sign reversals | 13.8 | 13.2 |
| A lane change: target lane changed again | 26% | 3% |
| A lane change: largest overshoot past the new centre | 1.31 m | 0.50 m |
| Quiet straight: steering reversals | 2.3 | 1.2 |

**Cause 1, after curves: the controller, not the network** (the teacher wiggles equally).
- **A target jump at curve ends.** MetaDrive moves the ego onto the next road segment only once it is about 1.2 m past the end of the curve. Until then the heading target (1 m ahead on the current lane) follows the arc's continuation. Then it jumps: on row 1 it went from +0.033 to −0.029 rad in one step, and the derivative term turned that into a +0.22 steering kick.
- **The PID is marginally stable at speed.** The gains are MetaDrive's IDM's, whose traffic drives at about 30 km/h, and a steering input yaws the car in proportion to speed. Without the kick, the oscillation still builds from ±0.02 to ±0.1 within 4 s, at about 2.5 Hz.
- **The integral terms wind up** and offset each other: −0.125 heading against +0.115 lateral on row 1. This is a hidden bias, not the wiggle.

**Fix, both options off by default** (`TacticalController(route_steer=, steer_ref_kmh=)`):
- `route_steer`: the lateral offset and the heading target are taken along the route (`RoutePath.local`, new `RoutePath.heading`).
- `steer_ref_kmh`: above that speed, steering is scaled by `steer_ref_kmh / speed`.

| Teacher, same 100 scenes | Original | Route steering | + scaled from 30 km/h | + scaled from 40 km/h |
|---|---|---|---|---|
| Steering reversals, 5 s after a curve | 13.2 | 10.0 | 0.24 | 0.54 |
| Steering reversals, 5 s after a lane change | 2.9 | 3.1 | 0.57 | 0.85 |
| Lane-change overshoot past centre | 0.13 m | 0.13 m | 0.17 m | 0.14 m |
| Successes | 98 | 98 | 98 | 98 |

40 km/h keeps the lane-change overshoot unchanged. With it, d10's reversals after a curve fell from 13.8 to 0.9, and on quiet straights from 2.3 to 0.2.

**Cause 2, after lane changes: d10's lane command.**
- **What happens:** once the centre has crossed into the new lane, the command hovers around the 0.3 threshold. 17 of the 24 re-targets went back towards the lane just left; 7 kept going one lane further for about 0.6 s.
- **Why:** commands are relative to the lane the centre is in. Just before and just after the line the observation is nearly the same, while the teacher's label flips at the line. This is the root of d6's weaving, now much reduced.
- **With the steering fix:** 18% of d10's lane changes re-target, against the teacher's 5%.
- **Tried and dropped:** holding the new lane until within 0.5 m of its centre (at most 2 s). Re-targets went from 18% to 20% and successes from 97 to 96, because the flicker continues after the car has settled. The option was removed.

**On the 499 avoidable T1 dev scenes, environment v2** (`teacher:` settings now accept controller options):

| Driver | Success (Wilson low) | Failures | Lead-brake | Obstacle | Steering change per step |
|---|---|---|---|---|---|
| Teacher | 489/499, 97.996% (0.964) | 6 collisions, 4 off-road | 256/260 | 233/239 | 0.034 |
| **Teacher, fixed steering** | **493/499, 98.8% (0.974)** | 6 collisions | 258/260 | 235/239 | **0.016** |
| d10 + guard | 486/499, 97.4% (0.956) | 7 stuck, 4 off-road, 2 collisions | 250/260 | 236/239 | 0.034 |
| **d10 + guard, fixed steering** | **487/499, 97.6% (0.958)** | 8 stuck, 4 collisions, **0 off-road** | 252/260 | 235/239 | **0.018** |

- **The wiggle caused every yellow-line off-road.** The fix removes all of them for both drivers (rows 190, 241, 267, 400 for d10) and halves the steering jitter.
- **The teacher now clears the gate on this panel** (493 against 490 needed).
- **d10 + guard:** 5 failures fixed, 4 new (rows 220 and 426 stuck, 298 and 418 collisions). Net +1, 3 short of 490.

**Correction: the gate needs 490 of 499, not 489.**
- `qualify.gate` tests `ok / n >= 0.98` exactly, and 489/499 is 97.996%: it printed as "98.0%" in an earlier table.
- Three earlier lines of this log are corrected in place: the d10 trace entry, the v2 guard entry and the braking-geometry entry.
- The teacher's earlier 489/499 is therefore just below the success rule on this panel.

**What a gate attempt can expect** (exact binomial for this gate on 500 fresh scenes): a driver whose true rate is 97.4% passes with probability about 16%, one at 98.0% about 58%, one at 99.0% about 99%. A qualification attempt needs a driver estimated about a point above 98%, which d10 + guard is not.

**Next, for tonight (author's plan): d11** with the braking layer, the guard and the fixed steering in the DAgger loop.

**Tests:** 53 pass. New: `test_steering_settles_after_a_curve_at_55_kmh`. On a curve-curve-straight road at 55 km/h, the steering flips 19 and 23 times in the 5 s after the two curve exits with the old controller, and 4 and 3 with the fix, closer to the lane centre.

## 2026-11-04 — d11, the full controller in the training loop: 490/499 on T1 dev, no crashes; a power cut survived

**d11** (`pretrain_bc --name d11 --tier T1 --controller guard`): d10's recipe (same teacher, network, rounds and tier), with the whole controller in the DAgger loop: `GUARD_CONTROLLER`, i.e. braking layer, lane-change guard and speed-scaled route steering. Started 22:56.

| d11 round | 0 | 1 | 2 | 3 | 4 | **5** |
|---|---|---|---|---|---|---|
| T1 val (200 scenes) | 71.5% | 89.0% | 90.5% | 84.5% | 97.0% | **97.5%** |
| Stuck / off-road / collisions | 38 / 17 / 2 | 16 / 4 / 2 | 16 / 2 / 1 | 25 / 0 / 1 | 5 / 0 / 1 | 4 / 0 / 1 |

Round 5 is `model_best_bc.zip` (sha256 `bc3ffcfb979a…`). The training script prints its validation as "98%"; it is 195/200.

**Power cut during round 5.**
- **State:** rounds 0–4 were finished and logged, and round 5 had written its data shard (23:56:58) and was fitting.
- **Checked before resuming:**
  - all six shards load completely, with values in [0, 1] and no zeroed rows (rounds 0–4: 485,653 samples, as logged);
  - every checkpoint loads, and `model_last.zip` is byte-identical to round 4;
  - the log has no torn line.
- **Resumed** with the same command at 06:12. It skipped rounds 0–4 and redid round 5 from round 4's network, as an uninterrupted run would have.

**On the 499 avoidable T1 dev scenes, environment v2:**

| Driver | Success (Wilson 95%) | Crash rate | Failures | Lead-brake | Obstacle | Gate rule on this panel |
|---|---|---|---|---|---|---|
| Teacher, fixed steering | 493/499, 98.8% [0.974, 0.994] | 1.2% | 6 collisions | 258/260 | 235/239 | pass |
| d10 + guard + fixed steering | 487/499, 97.6% [0.958, 0.986] | 0.8% | 8 stuck, 4 collisions | 252/260 | 235/239 | fail |
| **d11** | **490/499, 98.2% [0.966, 0.990]** | **0.0%** | 8 stuck, 1 timeout | 253/260 | **237/239** | **pass, at the minimum (490)** |

- **d11 is the first driver with no collision and no off-road** on the dev panel. Lane changes: 1.19 per scene; steering change per step: 0.019.
- **Training with the full controller paid off, as with the braking layer for d10.** Driven through the same controller, d10 scores 487. d11 solves 8 of d10's 12 failures; 4 remain (rows 134, 176, 298, 302).
- **What is left is stuck, mostly in lead-brake scenes:** 7 of the 9 failures (rows 12 as a timeout, 134, 227, 302, 406, 441, 452). Rows 134 and 302 were traced on 2026-11-03: the lead car stops 13 m ahead at the start, and the ego pulls out at walking pace and ends straddling the line beside it. The obstacle failures are 176 (a background car stopped across the line) and 298.
- **Expected outcome of a qualification attempt.** A driver whose true rate is 98.2% passes this gate on a fresh 498-scene panel with probability about 59% (exact binomial); at 98.5%, about 78%; at 99%, about 97%. The dev estimate is probably optimistic: the braking layer, the guard and the steering were all tuned on this panel. d11 itself was chosen on the validation panel, not this one.
- **Decision for the author:** attempt 2 with d11 now (about 1.5–2 h for all three tiers), or first remove the lead-brake stuck class for margin. The DESIGN.md deadline for qualification is 14 November.

**Viewer:** `.\.venv\Scripts\python.exe -m scripts.watch_driver --model runs\driver\d11\model_best_bc.zip --tier T1`; the model records its controller.

**Tests:** 53 pass.

## 2026-11-04 — qualification attempt 2 started and paused; the project page rewritten, with a replay for every driver

**Attempt 2 with d11, paused.** `scripts.qualify --model runs\driver\d11\model_best_bc.zip --attempt 2` was started at the author's request and paused at the author's request a few minutes later, before its first block of 20 T3 scenes finished.
- On disk: only `runs/qualification/attempt2_T3/panel.json`, which binds attempt 2 to d11 (sha256 `bc3ffcfb979a…`) and its controller. `episodes.jsonl` has 0 rows; T2 and T1 were not started. No outcome was recorded or seen, so the panel is still unused.
- Ctrl-C alone did not stop it: the worker pool restarted its workers after each interrupt. Closing the terminal tab ended it, and no Python process was left.
- **To resume:** the same command. A different model needs `--attempt 3`.

**`scripts.watch_driver`, new options** (test added):
- `--row 102` or `--row 134,302`: replay scenes of the development panel (the failed attempt-1 T1 panel), the rows this log names. It refuses a panel that passed.
- `--set threshold=0.3,aeb_ttc=2.5`: change the driver's controller settings (`none` switches a layer off), e.g. to watch one model with and without a fix.
- `--driver teacher60`: the 60 km/h teacher through the same controller.
- `--headless`: no window; it prints each scene's outcome, lane changes, mean speed and duration. One windowed replay (d4, row 408) gave the same outcome as headless.

**The project page** (the capstone progress artifact) was rewritten: every driver from d1 to d11, its problem, its fix, and a replay that shows the problem. Every replay was re-run headless today in environment v2, with these results:

| Replay | Today | Recorded |
|---|---|---|
| d2, row 102, `--traffic30` | collision, 0 lane changes, 14 s | collision |
| d3, row 102, `--traffic30` | success, 1 lane change, 70 s | success |
| d4, row 408 | collision, 4 lane changes, 16 s | collision (5 lane changes, environment v1) |
| d5, row 201 | collision, 30 lane changes, 28 s | collision, 30 |
| d6, row 339 | collision, 16 lane changes, 36 s | collision, 14 |
| d7, row 142 | stuck, 22 s | stuck |
| d8 round 5, row 28, `threshold=0.3` | collision, 24 s | collision |
| d9, row 28, `threshold=0.3` / with `aeb_ttc=2.5` | collision / success | collision / success |
| d9 + braking layer, row 454 / d10, row 454 | stuck / success | stuck / success |
| d10, row 36 / d10 + guard, row 36 | stuck / success | stuck / success |
| d10 + guard, row 267 / with fixed steering | off-road after 7 s / success | off-road / success |
| d10 + guard + fixed steering, row 34 / d11, row 34 | stuck / success | stuck / success |
| d11, rows 134 and 302 / teacher, row 134 | stuck, stuck / success | stuck, stuck / success |

- **Two recorded failures no longer reproduce,** and were not used. d9 + braking layer on row 319 (stuck in environment v1) now succeeds, probably because the braking layer has measured along the route since 2026-11-03. d10 + guard on row 190 (off-road in v2) now succeeds. That is not explained; outcomes have varied slightly between runs before (2026-11-02). The page uses row 267 instead.
- d1 and pilot 1 (end-to-end steering) cannot be replayed: the viewer no longer supports their sensors and actions. The page links their training recordings (`runs/driver/d1/recordings/steps_0003305472/lead_brake.gif`, off-road after 8.6 s; `runs/driver/d2_pilot1_endtoend/recordings/bc_round_02/cut_in.gif`, off-road after 26 s).
- The ten regression tests the page cites pass.

**Tests:** 54 pass.

## 2026-11-05 (night) — every tier, not only T1: where T2 and T3 stand at 60 km/h, and why

**Decision (author, 2026-11-04):** the driver must be good on every tier, not only T1. Qualification already tests T3, then T2, then T1 and freezes the first tier that passes; T3 contains every road block and event of T1 and T2. Qualification attempt 2 with d11 stays paused: run now, it would most likely freeze T1.

**Measured** on the attempt-1 T2 and T3 panels (development data; environment v2; `evaluate_controller`, 6,000 episodes). Success over the scenes at least one 60 km/h reference completes:

| Driver | T2 (456 scenes) | T3 (405 scenes) |
|---|---|---|
| `idm60` | 87.3% | 80.0% |
| `idm_cautious60` | 88.8% | 80.7% |
| expert | 55.0% | 53.8% |
| teacher, fixed steering (as measured on T1) | 87.9% (52 collisions) | 84.0% (62 collisions) |
| teacher with d11's whole controller (as it drives in training) | **89.7%** (34 collisions, 10 stuck, 3 timeouts) | **85.2%** (48 collisions, 9 stuck) |
| d11 | 90.6% (21 collisions, 8 off-road, 12 stuck) | 61.7% (88 off-road, 52 collisions) |

- **No driver, rule-based or learned, is near 98% on T2 or T3.** The teacher, the ceiling of imitation, is about 8 points short on T2 and 13 on T3.
- **d11 on T3:** it never saw a roundabout or an intersection in training. It completes 43 of 113 roundabout scenes; most of its T3 failures are off-road.

**The teacher's failures, traced** (`trace_fail.py`, session scratchpad; each of its 107 failures replayed, with what it touched at the end, where and when):

| Cause | T2 (47) | T3 (60) |
|---|---|---|
| Background car coming in from the side: pulling out or merging next to the ego, or crossing at a junction | 24 | 30 (13 at junctions) |
| Stuck behind a lead car stopped at the start (d11's remaining T1 class) | 8 | 9 |
| Succeeds on replay | 8 | 8 |
| Other (event vehicle, rear-ended, off-road) | 7 | 13 |

**Why background cars come in from the side** (step-by-step traces of 11 collisions):
- The ego holds its lane (lateral offset 0.0 m). A background car in the adjacent lane, slow or stopped (0–15 km/h, often queued behind the event), pulls into the ego's lane as the ego passes at 25–60 km/h. Its lateral distance shrinks from about 3.2 m to 2.4 m, and they touch side by side.
- MetaDrive's lane-change rule (`IDMPolicy.lane_change_policy`) accepts any gap over 15 m behind in the target lane (`SAFE_LANE_CHANGE_DISTANCE`), whatever the speed of the car coming up there. That suits traffic at one speed; it does not suit a 60 km/h ego passing a car pulling out at 10 km/h, which covers 15 m in about a second.
- At junctions, neither background traffic nor the teacher gives way: cross traffic at intersections and roundabouts drives into the ego, or two cars entering side by side have crossing paths (T3 rows 13, 80, 155, 410).
- The braking layer cannot prevent these: the other car enters the ego's path beside it, not ahead.

**Experiment, off by default: `sim.TRAFFIC_GAP_CHECK`** (environment variable `AVTEST_TRAFFIC_GAP=1`, result tag `traffic50-60-v2-gapcheck`; test added).
- With it on, a background car changes lanes only with a gap behind of 15 m plus 3 s of the closing speed of the vehicle coming up (`drivers.required_back_gap`): about 48 m for a 50 km/h ego against a car pulling out at 10 km/h.
- On the 5 traced T2 pull-outs it turns 3 collisions into successes (rows 7, 23, 97). Row 272 is an on-ramp merge, where the ramp's lane itself joins the road, so no lane change is decided. Row 361 most likely decided its change while the ego was more than 50 m back, beyond its view, and pulled out too slowly.
- It changes the test environment for every tier, so adopting it is the author's decision.

**Measured with it on** (the same panels and settings, 4,000 episodes; tag `traffic50-60-v2-gapcheck`). Success over each environment's own solvable scenes:

| Driver | T2 v2 | T2 gap check | T3 v2 | T3 gap check |
|---|---|---|---|---|
| `idm60` | 87.3% | 86.5% | 80.0% | 81.4% |
| `idm_cautious60` | 88.8% | 89.4% | 80.7% | 82.2% |
| expert | 55.0% | 56.2% | 53.8% | 55.3% |
| teacher with the whole controller | 89.7% (456) | **91.6%** (452) | 85.2% (405) | **86.4%** (398) |

- On the scenes solvable in both environments, the teacher fixes 15 and loses 4 on T2 (90.2% → 92.7%), and fixes 10 and loses 9 on T3 (86.6% → 86.9%). Replays alone change about 8 outcomes per tier, so the T2 gain is likely real and the T3 change is within noise.
- **It is not the lever that reaches 98%.** The teacher still fails 38 T2 scenes (30 collisions) and 54 T3 scenes (45 collisions). In environment v2, 19 of its 41 traced T3 collisions ended inside a junction (roundabout 7, intersection 7, T-junction 5), where nobody gives way and a lane-change rule does not reach. The gap-check failures are not traced.

**Also started tonight:** `pretrain_bc --name d12 --tier T3 --controller guard` (environment v2): d11's recipe trained on T3. It shows whether training on T3 removes d11's roundabout off-roads and whether T1 holds. `pretrain_bc --tier T3` and validation on 200 T3 scenes are new (test added; pipeline check passed).

**d12 (d11's recipe trained on T3)** finished at 04:00 (6 rounds, 2 h). Its best round on 200 T3 validation scenes is round 5: T3 71.5%, T1 93.5%, T2 80.5% (all validation scenes, not only solvable ones). `model_best_bc.zip` sha256 e80044b516dd. `bc_done.json` now also records the selected value (`selected_value`), since `best_val_success` is the T2 figure whichever tier selects.

Attempt-1 dev panels, environment v2, setting `0.3:off`, success over the scenes a 60 km/h reference completes (1,500 episodes):

| Driver | T1 (499) | T2 (456) | T3 (405) |
|---|---|---|---|
| d11 (trained on T1) | **98.2%** (8 stuck, 1 timeout) | **90.6%** | 61.7% (88 off-road, 52 collisions) |
| d12 (trained on T3) | 91.8% (35 stuck, 6 timeouts) | 86.2% (36 stuck, 21 collisions) | **76.8%** (42 stuck, 8 timeouts, 40 collisions, 4 off-road) |
| teacher with the whole controller | – | 89.7% | 85.2% |

- **On T3, d12 learned the junctions:** off-road falls from 88 to 4, and roundabout scenes completed rise from 43 to 77 of 113. Its crash rate on T3 (10.9%) is below the teacher's (12.1%).
- **It gets stuck far more, on every tier.** On T1, 38 of its 41 stuck or timed-out scenes have the event (a braking lead or a warning triangle) in the ego's own lane, and d12 changed lanes 0 or 1 times. d11 completes 34 of those 41, most with one lane change.
- **It changes lanes less:** 0.74–0.84 lane changes per episode against d11's 1.19–1.55. Its lane-change recall on its first 20,000 training samples is 0.41 at the selected round, against d11's 0.73. The training data are not short of lane changes: 13.8% of d12's labels are a change, against 12.8% of d11's. Why it fits them worse on T3 data is not yet known.

**d12 with a lower lane threshold** (the same panels; 3,500 episodes). Lane changes and steering change per step are over all 500 episodes:

| Threshold | T1 | T2 | T3 | Lane changes per episode (T1 / T3) | Episodes with ≥4 changes (T1 / T3) | Steering change per step (T1 / T3) |
|---|---|---|---|---|---|---|
| 0.3 | 91.8% | 86.2% | 76.8% | 0.80 / 0.70 | 9 / 10 | 0.022 / 0.024 |
| 0.2 | 94.0% | – | 79.5% | 1.21 / 1.09 | 40 / 30 | 0.024 / 0.030 |
| 0.1 | 97.8% (Wilson low 0.961) | 91.2% | 84.2% | 2.10 / 2.08 | 100 / 106 | 0.034 / 0.043 |
| 0.05 | 98.8% (Wilson low 0.974; 4 collisions) | – | 82.0% (crashes 14.8%) | 3.61 / 3.64 | 210 / 202 | 0.046 / 0.058 |
| d11 at 0.3, for comparison | 98.2% | 90.6% | 61.7% | 1.20 / 1.48 | 32 / 37 | 0.019 / 0.034 |

- **A lower threshold unsticks d12.** At 0.1, its stuck and timed-out scenes fall from 41 to 10 on T1, 40 to 15 on T2, and 50 to 18 on T3. On T2 it beats d11 and the teacher (91.2% vs 90.6% and 89.7%); on T3 it is a point below the teacher (84.2% vs 85.2%).
- **It weaves.** At 0.1, one episode in five has 4 or more lane changes, and steering changes 1.8 times as much per step as d11's on T1 (1.3 times on T3). At 0.05, T1 passes the gate's numbers, but 42% of episodes have 4 or more lane changes, and T3 gets worse (more collisions).
- **Reading (inferred from these results, not measured step by step):** in the stuck scenes, d12's lane command points the right way but too weakly to cross 0.3. A lower threshold also lets through the brief spikes elsewhere. The cure belongs in training (lane-change recall 0.41 against d11's 0.73), not in the threshold. The controller's other filters were tried before and rejected: lane commitment turned brief spikes into full lane changes (2026-11-02), and a lane debounce made decisions late enough to double collisions (2026-11-03).
- **Neither d11 nor d12 is ready for every tier:** d11 fails T3 (off-road at junctions), and d12 is stuck at 0.3 or weaves at 0.1. The teacher itself, at 85% on T3, caps what imitation can reach on that tier.

## 2026-11-05 — the teacher fixed first: four controller layers take it from 85% to 96.5% on T3

**Decision (author, 2026-11-05):** fix the teacher before retraining, since imitation cannot exceed it. Later the same morning: "continue autonomously until I come back, make the appropriate decisions". The environment stays v2; the traffic gap check stays off.

**Why the full-controller teacher failed** (step-by-step traces of 12 of its failures, and the end state of the 31 left after the first two layers; `trace_stuck.py`, `trace_traffic.py`, `debug_yield.py`, `trace_fail.py`, session scratchpad):
- **Stuck at the start** (T2 13 stuck or timed out, T3 11). Until its trigger, the lead-brake or cut-in event vehicle escorts the ego at the ego's own speed, so both start at rest, 9 m apart. The 60 km/h IDM does not pull away with a car that close, so the teacher takes the escort for a stopped car and commands a pass. Its heading during the change settles at about 10° from the lane, because the lane-change steering caps the lateral error at 1 m (needed at 60 km/h). At walking pace, a lane change then takes about 20 m. The car creeps up to the lead mid-change, and the braking layer holds it 1.5 m behind until the episode ends "stuck". The teacher without the braking layers completes 9 of the 13 T2 scenes.
- **Cars coming in from the side:** pull-outs next to a passing ego, and cross traffic inside junctions. The braking layer sees them only once they are in the ego's path, too late at 30-55 km/h.
- **Measured:** full brake gives 13-16 m/s² from 45 km/h, half brake about 10, full throttle about 3 m/s².

**Four controller options** (`avtest.tactical.TacticalController`, all off by default; tests added):
- `lat_cap_kmh=30`: below 30 km/h, the lateral cap grows as 1 m × 30 / speed, so a car pulls out from behind a stopped one as sharply as low speed allows.
- `yield_s=3`: every detected vehicle outside the ego's lane is projected for 3 s along its own lane, with its speed along and across it (`lane_track`). The ego is projected along its route at its current speed. If their bodies would overlap (`boxes_overlap`, rectangles with margins) and braking now would avoid it (8 m/s² assumed), the layer brakes fully. Velocities come from position changes between steps, as a tracker would estimate them: the scripted event vehicle reports a velocity along its path only, so a cut-in's sideways motion shows only in its positions.
- `side_guard`: a commanded lane change is replaced by "keep" while moving over would overlap a vehicle that staying in lane would not. On ramp roads, the teacher's lane changes for its route had moved it into a car driving alongside.
- `yield_accel`: when only accelerating (2.5 m/s² assumed) avoids a predicted overlap, it accelerates, unless the braking layer is braking. This targets the lead that recovers and hits an ego that has just moved back in front of it.

A teacher that passes a stopped vehicle only while closing in on it, or after it has stayed stopped for 2 s, was also tried and removed. Alone, it left the 6 traced T2 scenes stuck. With the other layers, it completed 17 of the 24 stuck scenes, against the original teacher's 18.

**Teacher on the attempt-1 dev panels** (environment v2; success over the scenes a 60 km/h reference completes; 3,500 new episodes):

| Controller | T1 (499) | T2 (456) | T3 (405) |
|---|---|---|---|
| `GUARD_CONTROLLER` (as d11 and d12 trained) | 97.0% (7 stuck, 8 timeouts) | 89.7% | 85.2% |
| + `lat_cap_kmh=30` + `yield_s=3` | **100%** | 96.7% (11 collisions, 3 stuck) | 96.0% (13 collisions, 2 off-road) |
| + `side_guard` + `yield_accel` (`YIELD_CONTROLLER`) | 99.8% (1 collision) | **97.4%** (8 collisions, 4 stuck) | **96.5%** (11 collisions, 2 stuck) |

- The last two layers fix 5 and break 2 scenes on T2, and fix 6 and break 4 on T3. The fixed T2 scenes include rows 7 and 364, the two traced lane changes into a car alongside, and two more collisions with a car beside the ego (rows 24 and 141). Speed and lane changes per episode are unchanged (38 km/h and 1.31 on T2).
- **The teacher is still short of 98% on T2 and T3.** 8 collisions remain on T2 and 11 on T3, not yet classified.
- An earlier version of `yield_s`, which used each vehicle's reported velocity, was stopped partway through the panels. Its 393 rows are in `*_yield-reported-velocity.jsonl` beside the result files, apart from the rest.

**d12 with these layers, without retraining** (setting `0.3:off+lat_cap_kmh=30+yield_s=3`): T1 97.6% (Wilson low 0.958), T2 95.2%, T3 90.1%, against 91.8%, 86.2% and 76.8% without them. Its stuck and timed-out scenes fall from 41/40/50 to 8/14/21 (T1/T2/T3), and its crash rate on T3 from 10.9% to 4.7%. Imitation labels do not change: the layers act after the decision.

**d13 started** (09:25): `pretrain_bc --name d13 --tier all --controller yield`. This is d12's recipe with two changes:
- each episode's tier is drawn from T1, T2 and T3 (new `--tier all`; the best round is chosen on the mean of the three tiers' validation);
- the controller is `YIELD_CONTROLLER`.

The aim is d11's lane changes on T1 and d12's junctions on T3 in one driver, trained on the states the new layers create, with fewer teacher demonstrations dropped as failures (d12 dropped 152 of 600 in round 0). A pipeline check passed (`runs/driver/d13_bccheck`).

**The fixed teacher in the gap-check environment** (`AVTEST_TRAFFIC_GAP=1`, still off by default; 1,000 episodes). It informs the author's pending decision on adopting the gap check:

| Teacher with `YIELD_CONTROLLER` | T2 | T3 |
|---|---|---|
| environment v2 | 97.4% (456 solvable scenes; Wilson low 0.955) | 96.5% (405; 0.943) |
| v2 + traffic gap check | **98.7%** (452; **0.971**; 6 collisions) | 97.0% (398; 0.948; 9 collisions) |
| on the scenes solvable in both, v2 / gap check | 98.2% / 99.1% (441) | 97.7% / 97.2% (389) |

With the gap check, the teacher meets the gate's numbers on T2 but not on T3. On T3 the gap check makes no measurable difference.

**d13** (`--tier all --controller yield`) finished at 11:14 (6 rounds, 1 h 50 min; teacher demonstrations dropped as failures: 22 in round 0, against d12's 152). Its best round on the mean of the three tiers' validation is round 5: T1 98.5%, T2 95%, T3 89.5% (all 200 scenes per tier). Lane-change recall on its first 20,000 training samples is 0.67 (d12: 0.41, d11: 0.73). `model_best_bc.zip` sha256 1d0b8eea5507.

Attempt-1 dev panels, environment v2, its own controller (`YIELD_CONTROLLER`, threshold 0.3), success over the scenes a 60 km/h reference completes (1,500 episodes):

| Driver | T1 (499) | T2 (456) | T3 (405) | Lane changes per episode, T1 / T2 / T3 | Episodes with ≥4 changes, T1 / T2 / T3 |
|---|---|---|---|---|---|
| teacher with `YIELD_CONTROLLER` | 99.8% | 97.4% | 96.5% | 1.08 / 1.31 / 1.19 | 19 / 21 / 17 |
| d11 | 98.2% | 90.6% | 61.7% | 1.20 / 1.44 / 1.48 | 32 / 49 / 37 |
| d12 + `lat_cap_kmh` + `yield_s` | 97.6% | 95.2% | 90.1% | 0.93 / 0.98 / 0.85 | 12 / 17 / 12 |
| **d13** | **99.8%** (Wilson low 0.989; 1 off-road) | **97.8%** (0.960; 6 collisions, 2 off-road, 2 stuck) | **92.6%** (0.896; 13 collisions, 10 stuck, 7 off-road) | 1.58 / 1.98 / 1.58 | 53 / 88 / 60 |

- **d13 is the best driver so far on every tier.**
  - T1: it matches the teacher.
  - T2: it is a little above the teacher, and short of the gate's 98% by one scene in 456 (crash rate 1.8%, within the 2% limit).
  - T3: it is 4 points below the teacher.
- **It changes lanes more than the teacher:** 1.6-2.0 changes per episode, and 4 or more in 11-18% of episodes. Its speed matches the teacher's (39-41 km/h on T1/T2).
- **Next:** T3 validation was still rising (87, 88, 85, 90% over rounds 2-5), so d13 is resumed for 3 more rounds (`--rounds 8`). Its round-5 model stays in `checkpoints/bc_round_05.zip`.

## 2026-11-05 — d13 round 7, the last rule-assisted driver; author decision: an end-to-end network

**d13 resumed** (rounds 6-8, 12:36). Validation (200 scenes per tier):

| Round | T1 | T2 | T3 | Lane-change recall |
|---|---|---|---|---|
| 6 | 98.5% | 96.0% | 84.5% | 0.46 |
| 7 | 100% | 95.5% | 89.5% | 0.52 |
| 8 | 99.5% | 96.5% | 86.0% | 0.55 |

The best is round 7 on the mean of the three tiers (95.0%, against round 5's 94.3%; `checkpoints/bc_round_07.zip`, sha256 e0a78d716160).

On the attempt-1 dev panels (environment v2, threshold 0.3, its own `YIELD_CONTROLLER`; success over the scenes a 60 km/h reference completes; lane changes over the same scenes):

| Driver | T1 (499) | T2 (456) | T3 (405) | Lane changes per episode, T1 / T2 / T3 | Episodes with ≥4 changes |
|---|---|---|---|---|---|
| teacher with `YIELD_CONTROLLER` | 99.8% | 97.4% | 96.5% | 1.08 / 1.33 / 1.21 | 19 / 19 / 14 |
| d13 round 5 | 99.8% (Wilson low 0.989) | 97.8% (0.960) | 92.6% (0.896; 13 collisions, 10 stuck, 7 off-road) | 1.58 / 1.97 / 1.61 | 53 / 77 / 49 |
| d13 round 7 | **100%** (0.992) | 97.6% (0.957; 6 collisions, 1 off-road, 4 stuck) | **93.1%** (0.902; 15 stuck, 13 collisions) | 1.16 / 1.20 / 1.04 | 21 / 15 / 8 |

- Round 7 weaves far less than round 5 and crashes less on T3 (3.2% against 4.9%), but is stuck more often.
- Its T2 failures and round 5's share no scene (10 and 11 failures).
- Of round 5's 30 T3 failures, 8 succeeded when replayed (`trace_sut.py`, session scratchpad). Some failures therefore do not reproduce.

**Why d13 stops behind warning triangles on T3.** This is the largest class of round 5's T3 failures. Traced with `probe_lane.py` and `probe_approach.py` (session scratchpad), which record the model's lane probabilities and, at the same states, the teacher's label:
- 7 stuck scenes end 4-8 m behind a triangle (rows 97, 107, 165, 231, 380, 416, 463). d13 made no lane change in 6 of them. The teacher completes all 7, with 1-3 changes. Round 7 is stuck in the same 6.
- The left and right probabilities do not cancel each other; P(right) stays near 0. From 35-40 m out the teacher labels "change" at every step, while the model mostly says "keep" (P ≈ 0.8-0.98). Where it does ask for the change (row 380: P(right) 0.53, 0.61, 0.37 over 2 s), "keep" comes in between, and the controller, which does not commit to a started change, steers back each time.
- It then slows and stops about 4 m behind the triangle (centres; a 1.2 m bumper gap). The emergency-braking layer holds the brake below a 1.5 m gap, and a car at rest cannot steer out. Near the end the model asks for the wrong side (left from the leftmost lane in rows 107, 380, 416).
- The lane-change guard never blocked the change in these traces.
- Lane commitment (`commit`), rejected on 2026-11-02, was to be re-tested with the guards in place. It was not run, after the decision below.

**Decision (author, 2026-11-05).** The author asked whether the driver is drifting away from PPO and imitation as controller layers are added. Facts given in answer:
- PPO has not trained a driver since d2 (2026-11-02): it degraded d2 after 2.3M steps. README and DESIGN.md still list PPO as a pipeline step.
- Every driver since d3 is imitation only.
- Five controller layers can override the network: emergency braking, predictive braking, the escape forward, the lane-change guard and the side guard. d12 driven without them scored 91.8 / 86.2 / 76.8% on T1 / T2 / T3, and with them 97.6 / 95.2 / 90.1%.

The author's decision: "i want the driver to be fully ai network, no matter how long the training takes, even if its 10 days". Offered (a) the network decides and a PID only steers to its lane, or (b) an end-to-end network that outputs steering and throttle with no controller, the author chose **(b)**.

Consequences:
- No hand-written rule acts on the SUT's actions. The rules stay only in the teacher, at training time.
- d13 round 7 is the last rule-assisted driver, kept as the baseline.
- Pilot 1 (2026-11-01), the only earlier end-to-end student, reached 31% with 40% off-road: its steering errors were as large as the corrections lane keeping needs. The new design must address that first.
- Up to 10 days of training puts the qualification deadline (14 November) at risk. The author accepted this.

## 2026-11-05 — the end-to-end driver: design, tests, and pilot criteria declared before running

**Design** (`avtest.policy.EndToEndModel`; `pretrain_bc --action e2e`). The network outputs MetaDrive's steering and throttle, and nothing acts on them: the model file records `END_TO_END` in place of a controller, and `SUTDriver` passes its output to the simulator. Validation, qualification and the search use `SUTDriver`, so they need no other change. Pilot 1's failure (steering errors of about 0.04 against corrections of about 0.02) is addressed by:
- **Inputs standardised** per feature (mean and std of round 0's data, stored in the model). Pilot 1 fed raw [0, 1] values, where lane-line and heading changes are tiny next to 720 lidar beams.
- **Motion inputs:** every input's change over the last 0.2 s (`FrameHistory`): lateral drift, yaw, and other vehicles' motion, including the scripted event vehicle's sideways motion, which its reported velocity omits. Training samples are every 2nd step, so a stored sample's change is its difference to the previous stored sample. Observations are rounded to float16 at drive time too, so training and driving inputs are identical.
- **One steering output per lane intent** (left / keep / right of the current lane, classified as before; conditional imitation, Codevilla et al. 2018, with the network predicting its own intent). A state where the teacher sometimes changes lane gets one lane's steering, not an average aimed between lanes.
- **Steering loss in units of each intent's label spread.** With one common scale, lane-keeping errors counted for almost nothing next to lane-change steering, about 10× larger. The synthetic test exposed this before any real run.
- 3 hidden layers of 512 (SiLU), throttle as 9 levels (as from d9), learning rate annealed from 1e-3 to 5e-5 within each round.

**Labels and data:**
- The teacher's own final action, after its full controller (`YIELD_CONTROLLER`: PID steering, emergency braking, predictive braking, guards). The intent label is the side of the lane that controller steered for (`tactical.steered_side`). The rules thus stay in the teacher only.
- **DART** (Laskey et al. 2017): half the teacher's episodes get steering noise (std 0.02, correlated over about 0.5 s), so the data shows the teacher steering back from off its line. The labels stay noise-free. DAgger rounds then add the student's own states, as before.
- Every 20th episode of round 0 is held out for steering metrics. Round 7 of d13 remains the rule-assisted baseline.

**Tests** (65 pass):
- the frame history and the stored samples give identical inputs;
- the fit learns steering per intent, and lane-keeping steering from the motion input: held-out error 0.0026 with it, 0.0155 with the motion input zeroed (labels' spread 0.047), so the test detects a missing motion input;
- `SUTDriver` drives an end-to-end model with no controller, resets its history every episode, and refuses a model whose recorded controller disagrees with its type;
- the rounds load in order with round-0 episodes held out;
- in the simulator, the stored labels are the teacher's final steering and throttle.

`pretrain_bc --name d14 --tier all --controller yield --action e2e --check` ran end to end (`runs/driver/d14_bccheck`).

**Pilot, criteria declared now** (`pretrain_bc --name d14 --tier all --controller yield --action e2e --pilot`: 3 rounds × 240 episodes, 100 validation scenes per tier; about 40 min):
- **C1, DAgger works:** the best mean validation of rounds 1-2 over the three tiers is above round 0's.
- **C2, lane keeping works:** off-road in ≤ 10% of the validation scenes of every tier in the best round (pilot 1: 40%).
- **C3, steering precision:** held-out steering error on lane-keeping steps, for the output of the teacher's intent (`steer_mae_keep_teacher_intent`), ≤ 0.01 in the best round: half the ~0.02 corrections lane keeping needs (pilot 1: about 0.04).
- **C4, on track:** in the best round, ≥ 60% on T2 validation and ≥ 75% on T1 validation (pilot 1's bar: 60% on T2).

If all pass, the full run follows (`--rounds` decided from the pilot's timing). If one fails, the cause is diagnosed first: a capacity test on the pilot's data (wider and narrower networks, held-out steering error), then traces.

## 2026-11-05 — end-to-end pilot: FAILED (C2, C3, C4); diagnosis; the lane-line beams flicker; lane model added

`pretrain_bc --name d14 --tier all --controller yield --action e2e --pilot` (`runs/driver/d14_pilot`, 13:16-14:00).

| Round | Samples | Held-out steering error, lane keeping (labels' spread 0.111) | T1 | T2 | T3 | Off-road T1 / T2 / T3 |
|---|---|---|---|---|---|---|
| 0 | 40,686 | 0.021 | 17% | 11% | 4% | 40 / 30 / 48 |
| 1 | 70,319 | 0.024 | 57% | 43% | 23% | 26 / 36 / 42 |
| 2 | 102,425 | 0.033 | 66% | 47% | 28% | 20 / 43 / 49 |

- **C1 PASS** (11% → 43% → 47% on T2).
- **C2 FAIL:** off-road 20-49%.
- **C3 FAIL:** steering error 0.033, against ≤ 0.01.
- **C4 FAIL:** 47% on T2 and 66% on T1.

No full run.

**Traces** (`trace_e2e.py`, session scratchpad: round 2 on 16 T1 dev scenes, with the teacher's label computed at the same states):
- In its own states, the model's steering differs from the teacher's by 0.06-0.36 on average. On teacher data the error is 0.03.
- It reverses steering 1.5-3 times per second, against the teacher's 0.3-1.2.
- On a straight road at 60 km/h (row 5) the car drifts ±0.4 m. The teacher would steer up to −0.17; the model outputs ±0.03.
- Off-road comes at 25-55 km/h, mostly in the first block.
- Row 1 is a missed lane change at low speed: the teacher steers 0.78, the model keeps its lane.

**Hypotheses tested:**
1. **The PID integral makes labels unobservable: rejected.** The integral (a sum of every past error in the episode) makes 0.015 of the teacher's mean steering of 0.021 on lane keeping above 40 km/h (`probe_pid.py`). The same 240 round-0 episodes collected with it on and off (same seeds; `integral_test.py`) gave held-out errors of 0.0223 and 0.026. The relative error was 22% of the labels' spread either way, and the teacher succeeded in 233 and 235 of 240. The option stays in the code (`TacticalController(integral=False)`), off.
2. **Capacity: not the limit** (`capacity_e2e.py`, pilot rounds 0-2, the same 2,410 held-out samples):

   | Network | Held-out lane-keeping error | Training loss |
   |---|---|---|
   | 2 × 256 | 0.044 | 0.49 |
   | 3 × 512 | 0.036 | 0.10 |
   | 3 × 1024 | 0.033 | 0.03 |
   | 3 × 512, steering from its own network on the first 64 inputs (ego state) | 0.0325 | 0.22 |

   The widest network fits its training data 3× better but is barely better held out.
3. **The observation: the cause found.** On a straight T1 road at steady speed, the teacher's true lateral offset changes by 0.2 cm per step on average (`probe_lanelines.py`). Yet every lane-line beam that sees a line (22 of 24) jumps by 2-7 m in 51-52% of the steps: it hits a dash of a broken line, then passes through the gap to the next line. The road-edge beams are steady, but they give the distance to the kerb, not the position in the lane. The network's only lane-position signal flickers every other step, and its 0.2 s change inputs for those beams are mostly that flicker. The tactical drivers never depended on it: their PID steered with the lane geometry itself.

**Changes (new driver d15; the d14 pilot's settings stay reproducible with `--no-lane-model --no-steer-net`):**
- **Lane model** (`avtest.sim.lane_model`; 13 values appended to the observation, 813 in all, for end-to-end drivers only; `sensor_config(813)`). This is what a camera's lane detection reports. It gives the centre line of the ego's lane along its route at 0, 5, 10, 20 and 40 m ahead in the ego's frame, the lane's width, and the lanes left and right of it on the route. The route is the one the teacher steers along (`RoutePath`, now with an unclamped projection for this use; the clamped one is unchanged for the controller). Test: on a straight road the points lie at their distances ahead, on a line angled by the heading error; the first point is the true offset from the lane centre within 2 cm; the offset never jumps like the beams. Older drivers keep their 800 inputs.
- **Steering network on the ego state and the lane model** (`steer_features`: the first 64 inputs plus the lane model, and their changes; 2 × 256). The trunk and its lidar no longer feed steering. Given the lane intent, the teacher's steering is a PID toward a lane, a function of those values alone.
- Qualification accepts the 813-input observation.
- These are two changes in one step, against the one-change rule: the steering network is meant to read the lane model. An offline ablation on the new pilot's data (with and without the steering network) will separate them.
- Tests: 67 pass. `pretrain_bc --name d15 --tier all --controller yield --action e2e --check` ran end to end (813 inputs, steering on 77).

**Pilot 2, criteria declared now** (unchanged from the first pilot): `pretrain_bc --name d15 --tier all --controller yield --action e2e --pilot`. C1: rounds 1-2 beat round 0 on the mean over the three tiers. C2: off-road ≤ 10% on every tier. C3: held-out lane-keeping steering error (teacher's intent) ≤ 0.01. C4: ≥ 60% on T2 and ≥ 75% on T1.

## 2026-11-06 — pilot 2: C1, C2 and C4 pass, C3 fails; the PID integral now matters; d16 started

`pretrain_bc --name d15 --tier all --controller yield --action e2e --pilot` (`runs/driver/d15_pilot`, 14:31-15:05 on 2026-11-05):

| Round | Samples | Held-out steering error, lane keeping (labels' spread 0.101) | T1 | T2 | T3 | Off-road T1 / T2 / T3 |
|---|---|---|---|---|---|---|
| 0 | 40,503 | 0.014 | 28% | 28% | 15% | 10 / 2 / 20 |
| 1 | 73,515 | 0.016 | 83% | 82% | 58% | 1 / 0 / 5 |
| 2 | 112,242 | 0.023 | 88% | 80% | 63% | 2 / 1 / 9 |

- **C1 PASS:** mean over the tiers 23.7% → 74.3% → 77.0%.
- **C2 PASS:** off-road ≤ 9% on every tier, against 20-49% in pilot 1.
- **C3 FAIL:** 0.023 against ≤ 0.01.
- **C4 PASS:** T2 80%, T1 88%.

Collisions are now the main failure in round 2: T1 4, T2 13, T3 25, against off-road 2 / 1 / 9 and stuck 6 / 6 / 3.

**C3 diagnosed:**
- **The integral test repeated with the lane model and the steering network** (`integral_test.py 240 lane`, the same 240 round-0 episodes by seed). The held-out error was 0.014 with the PID integral and 0.009 without it: 13.9% and 7.7% of the labels' spread. The integral-on result reproduces pilot 2's round 0 exactly. Without the lane model the integral made no difference (2026-11-05), because the flickering beams dominated the error.
- **The held-out error rises across rounds** (0.014 → 0.023), as in pilot 1. The held-out samples are round-0 teacher episodes, whose share of the training data falls from all of it to a third by round 2. This is not yet explained.
- **Ablation of the steering network** (pilot 2's rounds 0-2; `capacity_e2e.py`): held-out lane-keeping error 0.0205 with it, 0.0293 with steering from the shared trunk. The trunk's training loss is half (0.11 against 0.23), so it fits steering from inputs that do not generalise. The steering network is justified on its own.

**The teacher without the integral** (`YIELD_CONTROLLER` + `integral=0`) on the attempt-1 dev panels (1,500 episodes; success over the scenes a 60 km/h reference completes):

| Teacher | T1 (499) | T2 (456) | T3 (405) |
|---|---|---|---|
| with the integral | 99.8% (1 collision) | 97.4% (Wilson low 0.955; 8 collisions, 4 stuck) | 96.5% (0.943; 11 collisions, 1 off-road, 2 stuck) |
| without | 100% | **98.0%** (0.963; 6 collisions, 3 stuck) | 95.6% (0.931; 15 collisions, 3 stuck) |

- The mean over the three tiers is the same (97.9%).
- On T3, 10 scenes fail only without the integral and 6 only with it, so the 0.9-point gap is inside the run-to-run variation seen before (2026-11-05: d13's T2 failures in two rounds shared no scene).
- Speed (32.7 km/h on T3), lane changes (1.21) and steering change per step are unchanged.

**Decision** (mine, under the author's "go ahead"):
- The full run uses the teacher without the integral: `tactical.YIELD_PD_CONTROLLER`, `pretrain_bc --controller yield_pd`. Otherwise its settings are pilot 2's.
- It gets a new name, d16, so that d15 stays pilot 2's configuration.
- The integral fix was tested on round-0 data and on the teacher's dev panels, not in a third pilot. The full run validates every round on 200 scenes per tier, so a regression shows within its first rounds.

**d16 started** (2026-11-06, about 02:45). Checks first:
- 67 tests pass;
- `pretrain_bc --name d16 --tier all --controller yield_pd --action e2e --check` ran end to end (integral off, lane model, steering network);
- 59 GB of disk free (about 0.45 GB of data per round).

Command, in a terminal tab:

    .venv\Scripts\python.exe -m scripts.pretrain_bc --name d16 --tier all --controller yield_pd --action e2e --rounds 12

This is 13 collections (rounds 0-12) of 600 episodes, each fitted for 20 epochs on all data so far, and validated on 200 T2, 200 T1 and 200 T3 scenes. Expected duration: about 6-7 h; per round about 10 min of collection and 10 min of validation, plus a fit that grows to about 25 min. A watcher reports completion, the end of all Python processes, or 60 minutes without a file change. The app keeps the computer from idle-sleeping while the session is active.

## 2026-11-06 — d16, the end-to-end driver: 99.4 / 96.9 / 89.4% on the dev panels; missed braking traced

**d16** (`--controller yield_pd --action e2e --rounds 12`; 02:45-09:58, 7.2 h, 1,415,265 samples). Validation, 200 scenes per tier:

| Round | T1 | T2 | T3 | Collisions T1 / T2 / T3 | Off-road T1 / T2 / T3 | Held-out lane-keeping steering error |
|---|---|---|---|---|---|---|
| 0 | 32.5% | 41.5% | 21% | 82 / 95 / 80 | 39 / 9 / 57 | 0.0057 |
| 1 | 86% | 82.5% | 63% | 20 / 28 / 52 | 2 / 3 / 9 | 0.0046 |
| 3 | 97.5% | 91% | 70.5% | 2 / 17 / 43 | 0 / 0 / 3 | 0.0045 |
| 7 | 99.5% | 90% | 79.5% | 1 / 20 / 33 | 0 / 0 / 0 | 0.0039 |
| 12 (best) | 99.5% | 91% | 79.5% | 1 / 17 / 37 | 0 / 0 / 0 | 0.0034 |

- Steering is solved: off-road is near zero on every tier.
- The held-out steering error falls every round, where in both pilots it rose. C3's 0.01 is met from round 0.
- T2 and T3 validation have plateaued since about round 5.
- The steering error the log prints (own intent, all steps) rises from 0.013 to 0.022. That is the intent head: on held-out teacher states its lane-change recall falls from 0.91 to 0.80, and its false changes rise from 0.4% to 2.6% of steps. Steering precision does not fall.
- Round 12: `checkpoints/bc_round_12.zip`, sha256 49eaa62a82bc.

**Attempt-1 dev panels** (environment v2; success over the scenes a 60 km/h reference completes):

| Driver | T1 (499) | T2 (456) | T3 (405) |
|---|---|---|---|
| d13 round 7 (tactical network + rule layers) | 100% | 97.6% (Wilson low 0.957; crash 1.5%) | 93.1% (0.902; 13 collisions, 15 stuck) |
| **d16 round 12 (end-to-end, no rules)** | **99.4%** (0.982; 3 collisions) | **96.9%** (0.949; 11 collisions, 1 off-road, 2 stuck; crash 2.6%) | **89.4%** (0.860; 39 collisions, 1 off-road, 2 stuck, 1 timeout; crash 9.9%) |
| teacher, `YIELD_PD_CONTROLLER` | 100% | 98.0% | 95.6% |

- The network drives within 0.6, 0.7 and 3.7 points of the rule-assisted d13.
- It changes lanes about as often as the teacher (1.10 / 1.14 / 0.99 per episode against 1.08 / 1.30 / 1.20).
- Its failures are mostly other scenes than d13's (T2: 13 only d16, 10 only d13, 1 both).
- The gap to the gate is collisions: 2.6% on T2 against the 2% limit, and 9.9% on T3.

**Failures traced** (`trace_e2e_crash.py`, session scratchpad: each failed scene replayed with the teacher's label computed at the same states):
- **Replay:** 7 of the 14 T2 failures and 13 of the 43 T3 failures succeed. Half of T2's failures do not reproduce.
- **The 30 reproduced T3 failures:**
  - **Missed braking: 14.** The teacher, at the same states, brakes hard much more often in the last 3 s: 7 for traffic coming from the side, 4 for traffic ahead, 3 for the cut-in vehicle from the side.
  - 5 struck from behind.
  - 5 against a warning triangle at walking pace, while the lane intent flips between sides and "keep" and the teacher's stays on one side: the change from a standstill behind a triangle that d13 also failed.
  - 5 other contacts with traffic.
  - 1 timeout.
- **Braking deficit:** over the last 3 s of all reproduced T3 collisions, the teacher's labels hold a hard brake on 380 steps, the network on 169.
- **On held-out teacher data**, round 12 catches 55% of the teacher's hard brakes and brakes hard on 3.4% of the other steps. The braking is mistimed, not only missing.

**Interventions on d16** (attempt-1 dev panels; success over the scenes a 60 km/h reference completes; collisions in brackets; steering change per step averaged over all 500 scenes):

| Variant | T2 (456) | T3 (405) | Steering change per step, T2 / T3 |
|---|---|---|---|
| d16 round 12, intent threshold 0.3 | 96.9% (11) | 89.4% (39) | 0.063 / 0.075 |
| fine-tune, unweighted: the control (4 epochs on all of d16's data, learning rate 3e-4) | 95.4% (18) | 90.4% (33) | 0.066 / 0.076 |
| **fine-tune, hard-braking levels weighted ×3** | **97.4%** (8; crash 2.2%) | **91.6%** (28) | 0.066 / 0.079 |
| fine-tune, steering network without the 24 lane-line beams | 96.1% (17) | 88.9% (41) | 0.063 / 0.072 |
| intent threshold 0.5 | 96.5% (14) | 90.4% (35) | 0.057 / 0.066 |
| intent threshold 0.7 | 96.5% (15) | 89.4% (40) | 0.053 / 0.063 |
| blended steering (intent probabilities mix the three steering outputs) | 95.8% (15) | 88.9% (39) | 0.059 / 0.071 |

**Run-to-run variation is large.** Fine-tuning alone moved T2 by 7 scenes. The default and blended decodings of the same model share 20 of their 43 and 45 T3 failures.

**Brake weight** (`fit_end_to_end(brake_weight=)`, `pretrain_bc --brake-weight`; test: on uncertain synthetic braking it raises recall from 0.16 to 0.67):
- On held-out teacher data it moves little: hard-brake recall 0.53 → 0.58, false hard brakes 3.5% → 4.6% of steps.
- In closed loop it beats its control on both tiers: +9 scenes and 10 fewer collisions on T2, +5 scenes and 5 fewer on T3, with no more stuck episodes.
- **Adopted** for the next run.

**Steering jitter.** d16's steering changes 2.5-3× as much per step as d13's (0.022 on T2, 0.030 on T3). Probed on 10 T1 scenes (`probe_jitter.py`):
- The lane intent switches on 6.4% of steps. Each switch changes the steering output used, by 0.42 on average, and these switches carry 65% of all steering change.
- With the intent steady, the steering changes 0.016 per step, against 0.024 for the teacher's labels at the same states.
- The fixes tested act at decoding time without retraining: a higher intent threshold, and steering blended by intent probability (`EndToEndModel.steer_blend`; `evaluate_controller` setting `0.3:blend`; test added). They cut the steering change per step by at most 16% and do not change success. Rejected; the options stay in the code, off.
- Removing the lane-line beams from the steering network changes neither. Rejected.
- The jitter is a comfort issue; these data show no failures caused by it.

**d17** (started 12:10): d16's settings plus `--brake-weight 3`, trained from scratch so that it compares with d16 by one change:

    .venv\Scripts\python.exe -m scripts.pretrain_bc --name d17 --tier all --controller yield_pd --action e2e --rounds 12 --brake-weight 3

Expected duration: about 7 h, like d16.

## 2026-11-07 — d17 (brake weight ×3 in training): no gain over d16; the end-to-end driver plateaus

**d17** finished at 23:37 on 2026-11-06 (11.5 h; rounds took 40-94 min against d16's 15-56 min, with other applications running on the computer; no sleep event). Validation, 200 scenes per tier:

| Round | T1 | T2 | T3 | T2 collisions / off-road / stuck | Held-out hard-brake recall | False hard brakes |
|---|---|---|---|---|---|---|
| 0 | 37% | 41.5% | 19.5% | 84 / 14 / 19 | 0.55 | 0.5% |
| 1 | 90% | 79% | 62.5% | 33 / 4 / 5 | 0.61 | 1.0% |
| 3 | 98.5% | 91.5% | 75.5% | 16 / 0 / 1 | 0.58 | 2.2% |
| 8 | 100% | 92.5% | 77% | 14 / 0 / 1 | 0.54 | 4.0% |
| 11 (best) | 98.5% | 93% | 81.5% | 14 / 0 / 0 | 0.53 | 3.8% |
| 12 | 99% | 93% | 80% | 13 / 0 / 1 | 0.54 | 3.6% |

The weight raises hard-brake recall in the first rounds (0.61 against d16's 0.53), but it returns to d16's level (0.53-0.55) as the student's own states fill the data, while false hard brakes end slightly higher (3.6-3.8% against 3.4%).

**Attempt-1 dev panels** (round 11, sha256 ec548f5347f8; success over the scenes a 60 km/h reference completes):

| Driver | T1 (499) | T2 (456) | T3 (405) |
|---|---|---|---|
| d13 round 7 (tactical network + rule layers) | 100% | 97.6% (crash 1.5%) | 93.1% (crash 3.2%) |
| d16 round 12 (end-to-end) | 99.4% (0.982) | 96.9% (0.949; crash 2.6%) | 89.4% (0.860; crash 9.9%) |
| **d17 round 11 (end-to-end, brake weight 3)** | **99.6%** (Wilson low 0.986; 2 collisions) | **97.1%** (0.952; 12 collisions, 1 stuck; crash 2.6%) | **89.4%** (0.860; 35 collisions, 5 stuck, 2 off-road, 1 timeout; crash 9.1%) |
| teacher, `YIELD_PD_CONTROLLER` | 100% | 98.0% | 95.6% |

- d17 equals d16 within the run-to-run variation. Their failures overlap little: T2 9 only d16, 8 only d17, 5 both; T3 23 / 23 / 20.
- Speed, lane changes and steering change per step are unchanged (T3 0.079 against 0.075).
- The fine-tune's gain with the same weight (97.4% / 91.6% on T2 / T3, 2026-11-06) did not carry over to training with it from scratch. The fine-tune comparison rested on two models and a variation of about 7 scenes, so it was within noise.

**Where the end-to-end driver stands:**
- **T1:** it meets the gate's numbers on the dev panel (99.6%, Wilson low 0.986, crash 0.4%).
- **T2:** it is 0.9 points short of 98% and above the 2% crash limit.
- **T3:** it is 6 points below the teacher, and collisions dominate.
- Since about round 5 of both runs, further DAgger rounds have not raised T2 or T3. The student sits 1-6 points below its teacher (98.0% / 95.6% on T2 / T3).

## 2026-11-07 — the author's T3 requirement; which braking the network misses; object list added; d18 started

**Requirement (author, 2026-11-07):** "T3 needs to be atleast 94%". The end-to-end driver is at 89.4% on the T3 dev panel. The teacher it imitates is at 95.6%, and the rule-assisted d13 at 93.1%.

**Which teacher brakes d17 misses** (`brake_causes.py`, session scratchpad: the teacher drives 120 T3 training scenes, 50,118 steps; each of its hard brakes is attributed to its cause, and d17 round 11 decides at the same states with the same inputs):

| Teacher's hard brake caused by | Steps | d17 brakes hard on the same step | within ±0.5 s |
|---|---|---|---|
| emergency braking (time to collision, or gap) | 457 | 43% | 87% |
| predictive braking for traffic from the side (`yield_s`) | 551 | **24%** | **77%** |
| its own car-following (IDM) | 790 | 52% | 90% |

- On the teacher's escape forward (171 steps), d17 gives full throttle on 49% of them.
- **Spurious braking:** d17 brakes hard on 6.5% of the steps where the teacher does not. Half of its 3,877 hard-brake steps have no teacher hard brake within ±1 s, about 16 per episode.
- Most of the miss is timing: the throttle decision flips between levels from step to step.
- Predictive braking is the worst even with ±0.5 s allowed. Its labels depend on where other vehicles will drive along their own lanes. The observation does not show that: MetaDrive's 4 nearest vehicles have position and velocity but no heading or path, and lidar shows no motion.

**Decoding the throttle as the probability-weighted mean of the levels** (`EndToEndModel.throttle_mean`; `evaluate_controller` setting `0.3:tmean`; test added), d17 round 11 on the dev panels:
- T3: 90.9% (31 collisions) against 89.4% (35); throttle change per step 0.258 against 0.283.
- T2: 95.4% (16 collisions, 2 off-road) against 97.1% (12).

The two tiers move in opposite directions by 6 and 8 scenes, within the run-to-run variation. Rejected; the option stays, off.

**Object list** (`avtest.sim.object_list`; 120 values appended after the lane model, 933 inputs; end-to-end drivers only, `pretrain_bc --object-list`). This is what a perception tracker and prediction module report:
- the 10 nearest objects the ego's lidar detects within 60 m, nearest first;
- for each, whether it is a vehicle, its position and heading in the ego's frame, and its velocity from its position change since the previous step (as the teacher's predictive braking estimates it);
- for vehicles, its predicted position at 1.5 s and 3 s along its own lane (`tactical.lane_track`, the teacher's own prediction).

The teacher's predictive braking then depends on inputs the network has. The steering network does not see the object list.

Test (`tests/test_lane_model.py`): the lead vehicle of a lead-brake scene appears at its true position within 5 cm, heading the same way, with its speed within 1 m/s and its predicted positions within 2 m; a warning triangle appears as a static object with no motion. Objects beyond 60 m are left out. Qualification accepts the 933-input observation. 71 tests pass; `pretrain_bc --name d18 --tier all --controller yield_pd --action e2e --object-list --check` ran end to end.

**d18** started at 01:40: d16's settings plus the object list, one change. No brake weighting, since d17 showed no gain from it.

    .venv\Scripts\python.exe -m scripts.pretrain_bc --name d18 --tier all --controller yield_pd --action e2e --rounds 12 --object-list

Expected duration: 8-12 h. d16 took 7.2 h at night, and d17 11.5 h with other applications running.

## 2026-11-07 — d18: the object list does not help; outcomes are not repeatable within a process; the teacher's brake labels flip

**d18** finished at about 13:40 (12.0 h). Its best round, 9, was chosen on mean validation: 91.7%, against d17's 91.0%. Dev panels, `evaluate_controller --settings 0.3:off` (d18 round 9, sha256 `99a26533d8f9…`):

| Driver | T1 (499 solvable) | T2 (456) | T3 (405) |
|---|---|---|---|
| **d18 r9** (+ object list) | 99.6% (2 collisions) | 96.5% (13 collisions, 3 stuck) | **86.9%** (47 collisions, 2 off-road, 3 timeouts) |
| d17 r11 | 99.6% | 97.1% | 89.4% |
| d16 r12 | 99.4% | 96.9% | 89.4% |
| PD teacher | 100% | 98.0% | 95.6% |

- On T3 d18 is 2.5 points below d17. That is about one standard error of the difference (2.3 points): no gain, and no proven loss either.
- **Brake causes** (`brake_causes.py`, the same 120 T3 teacher episodes as for d17):
  - Predictive braking for side traffic: 23.2% caught on the same step (d17 24%), 74.5% within 0.5 s (d17 77%).
  - Emergency braking: 49% and 90%.
  - Car-following: 53% and 92%.
  - Hard brakes where the teacher does not brake: 6.5% of steps. 48.6% of d18's hard brakes have no teacher hard brake within 1 s.
- The object list gave the network the inputs of predictive braking, but it did not learn to use them. **Rejected as a fix for T3.**

**Outcomes are not repeatable within a process.**
- `trace_e2e_crash.py` replayed d18's 53 T3 failures, and 19 of them succeeded.
- Probe (`probe_determinism.py`, session scratchpad): the same driver drove the same scene twice, back to back, in one environment.
  - The ego's position differs by about 1e-10 m after the first step.
  - The other vehicles' observed values differ by about 5e-5 at step 1.
  - The trajectories end up tens of metres apart.
  - Row 101 ended in a collision the first time and in a success the second. Rows 53 and 96 diverged by 35 m and succeeded both times.
- Computing the teacher's label alongside the driver is not the cause: two plain drives diverge the same way.
- Qualification already showed this. In attempt 1, failures that did not reproduce on replay: 23 of 154 on T3, 7 of 55 on T2, 2 of 22 on T1.
- Consequences:
  - For a given driver, a scene's outcome is a random draw. A dev-panel rate is still an unbiased estimate of the driver's success probability on those scenes, with binomial noise of about ±1.5 points at 90% on 405 scenes.
  - The gate's statistics are unaffected (one draw per scene).
  - The differences between d16, d17 and d18, and the small overlap of their failure sets, are largely this noise.
  - A failure replayed for diagnosis reproduces only about two times in three.

**The teacher's brake labels flip on the student's trajectories.**
- In d18's T3 crash traces, the teacher's throttle label, sampled every 0.5 s over the last 3 s, often switches between full brake and throttle (rows 216, 250, 280, 369).
- Its emergency and predictive brakes are thresholds on the current state: time to collision below 2.5 s, or a predicted overlap within 3 s. Near a threshold, nearly identical inputs get "brake" or "go".
- The network learns probabilities near 50% at those states, and its most likely throttle level changes from step to step. It brakes late or releases early: in rows 264, 381 and 442 it brakes for one sample and accelerates while the teacher keeps braking.
- The teacher's car-following throttle is also smoothed with its previous output (`smooth=0.5`). The student cannot see that state, but it decays within 2–3 steps.

**Where imitation stands.** Three DAgger variants (d16: lane model; d17: + brake weight; d18: + object list) reach 87–89% on T3, and their teacher 95.6%. Reaching 94% by imitation alone would need a student within 1.6 points of its teacher. Ours are 6–9 points below, and the gap has not narrowed with more inputs, weighting or rounds.

**Next: PPO fine-tuning of the end-to-end network** (`avtest/finetune.py`, `scripts/finetune_rl.py`). This is my choice of method, within the author's requirements: "fully AI network" and "T3 needs to be atleast 94%".

Imitation scores the network by agreement with labels that flip at braking thresholds. Reinforcement learning scores its own braking by what happens next, so it can also exceed the teacher. The driver stays the network alone, driving with the most likely throttle level and no controller.

- **What is trained.** The throttle/brake output, as a policy over its 9 levels: during training a level is sampled from the throttle logits. Lane intent and steering are decided as when driving and are not explored.
  - Steering has its own subnetwork, which the throttle loss cannot reach.
  - Intent shares the trunk with the throttle. Distillation (KL to the imitation network's intent, weight 10) holds it.
- **Loss.** Clipped PPO (clip 0.2, 4 epochs, epochs stop early past 1.5 × 0.02 approximate KL), plus 0.05 × KL(policy ‖ imitation policy) on the throttle levels. That KL direction lets the policy settle on one of two levels the imitation network found equally likely, as at a braking threshold.
- **Critic.** A separate 512-512 network on the same inputs, trained alone for the first 8 iterations.
- **Reward.** The training environment's: progress 0.05/m, speed, success +20, failure −30 (collision, off-road, stuck, timeout). Returns are scaled by 0.1 for the critic. γ 0.99, GAE λ 0.95.
- **Iteration.** 64 training episodes on 8 workers, tiers T1/T2/T3 drawn 0.2/0.3/0.5.
- **Validation.** Every 20 iterations, as for imitation rounds: the 200-scene panel as T2, its first 100 as T1, all 200 as T3. `model_best_rl.zip` is the checkpoint with the best mean of the three.
- **Tests** (`tests/test_finetune.py`, 6, synthetic):
  - The episode inputs equal the driving frame history.
  - Sampled actions steer exactly as when driving, and levels are drawn with the policy's probabilities.
  - GAE equals discounted returns at λ = 1 and the one-step TD errors at λ = 0.
  - PPO moves braking to the states whose advantage rewards it, while steering stays bit-identical and intent within 0.05.
  - With zero advantage the policy stays at the imitation policy, and the KL limit stops epochs early.
  - The critic learns returns (explained variance above 0.9).
- **Check run** (`--check`, 2 workers, 3 iterations, with a resume after the second):
  - The log-probabilities recomputed in the learner match the sampled ones to 1e-4.
  - Distilled steering error 0.
  - Checkpoints load as ordinary drivers in validation.

**r1** started at 14:38. It fine-tunes d18 round 9 (`runs/driver/d18/model_best_bc.zip`): learning rate 3e-5 (critic 3e-4), 8 critic-only iterations, then PPO, 300 iterations.

    .venv\Scripts\python.exe -m scripts.finetune_rl --name r1 --init runs\driver\d18\model_best_bc.zip --lr 3e-5 --critic-warmup 8

- First iterations: about 24,000 steps and 1.4 min each, 6–7 of them collecting.
- The sampled policy's training success on T3 was 78%, 83% and 97% (27–30 episodes each). The most likely level gives 82.5% on the T3 validation panel, so sampling the throttle does not make the policy much worse to start from.
- The critic's explained variance was 0.82 by the third iteration.
- Expected duration about 9 h, including 15 validations of about 8 min.
- When it finishes, the best checkpoint goes onto the T3/T2/T1 dev panels against d17/d18 and the 94% requirement.

**r1 paused** at the author's request, 17:11, after iteration 66. A `STOP` file was used; the run stopped cleanly at an iteration boundary, and the `STOP` file was removed. To continue, run the same command; it resumes from `rl_state.pt`.

Validation so far (200-scene panel, all scenes counted, the most likely throttle level):

| Iteration | T1 (100) | T2 (200) | T3 (200) | T3 collisions |
|---|---|---|---|---|
| d18 r9 (start) | 100% | 92.5% | 82.5% | 31 |
| 20 | 100% | 90.5% | 80.5% | 35 |
| 40 | 100% | 90.5% | 79.0% | 38 |
| 60 | 100% | 92.5% | 80.5% | 31 |

- The author saw T3 at 96% in the console. That was the sampled policy's training success on 23 T3 training episodes at iteration 63. Iterations 61 and 62 gave 70% and 69%.
- Pooled over blocks of iterations, the sampled policy's T3 training success stays flat: 82.6% (iterations 1–8, critic only), 79.8% (9–20), 83.4% (21–40), 79.2% (41–60), 82.4% (61–66).
- No gain yet after about 1.6M steps. The KL to the imitation policy rose from 0.016 to 0.029, and intent distillation stays at 0.001.
- Iterations took 1.5–2.0 min, longer than at the start.

## 2026-11-09 — r1 (PPO fine-tuning) ended at iteration 259 when the laptop was switched off: no gain

The author resumed r1 at about 20:04 on 2026-11-07. The laptop was switched off during the night: the last files are from 00:44 on 2026-11-08. At that point iteration 260 had been trained and saved as a checkpoint, and its validation was running. `rl_state.pt` holds iteration 259, and `rl_log.jsonl` has 259 iterations (6.48M steps) of the planned 300.

Validation (200-scene panel, all scenes counted, the most likely throttle level), every 20 iterations:

| | T1 | T2 | T3 | T3 collisions |
|---|---|---|---|---|
| d18 r9 (start) | 100% | 92.5% | 82.5% | 31 |
| r1, iterations 20–240 (12 checkpoints) | 99–100% | 90.0–92.5% | 77.5–81.5% | 31–38 |

- No checkpoint beat the start on T3. The best by mean validation is still iteration 60 (91.0%).
- Training is flat as well:
  - The sampled policy's T3 training success was 82.2, 80.8, 82.1, 81.2, 81.6, 82.6 and 83.3% over successive blocks of 40 iterations.
  - The mean return stayed at 32.3–32.9.
- The policy barely moved:
  - The KL to the imitation policy reached only 0.035.
  - The mean approximate KL per update was 0.0055, against a 0.02 target.
  - The clip fraction was 0.04.
  - Intent distillation stayed at 0.001.
- The critic explained 0.82 of the return's variance. Iterations took 1.1–1.2 min at night.
- Conclusion: at this step size (learning rate 3e-5, KL coefficient 0.05, 64 episodes per iteration), PPO does not improve the driver in 6.5M steps. The remaining 41 iterations are not worth running.

**r2: PPO pilot with bigger steps** (author: "Yes, run the pilot"). Started at about 08:05, from d18 round 9 again. Changes from r1:
- learning rate 1e-4 (r1 3e-5);
- KL coefficient 0.01 (0.05);
- 128 episodes per iteration (64);
- tiers T1/T2/T3 drawn 0.1/0.2/0.7 (0.2/0.3/0.5);
- 5 critic-only iterations (8);
- 80 iterations, validated every 20.

    .venv\Scripts\python.exe -m scripts.finetune_rl --name r2 --init runs\driver\d18\model_best_bc.zip --lr 1e-4 --kl-coef 0.01 --episodes 128 --tiers T1:0.1,T2:0.2,T3:0.7 --critic-warmup 5 --iterations 80

- Iterations take about 2 min (50,000–55,000 steps each).
- In the first two PPO iterations the KL limit stopped the epochs after 2 of 4:
  - approximate KL per update 0.012 and 0.008 (r1's mean: 0.0055);
  - KL to the imitation policy 0.010, then 0.014 (r1 took 20 iterations to reach 0.016).
- Expected to end at about 11:20.
- The question it answers: does T3 validation rise above the start's 82.5% when the policy is allowed to move?

## 2026-11-09 — r2 (PPO pilot with bigger steps): no gain either

r2 finished all 80 iterations (4.09M steps); `rl_done.json` is from 11:07. Validation (200-scene panel, all scenes counted, the most likely throttle level):

| | T1 | T2 | T3 | T3 collisions | KL to imitation |
|---|---|---|---|---|---|
| d18 r9 (start) | 100% | 92.5% | 82.5% | 31 | 0 |
| iteration 20 | 100% | 90.5% | 77.0% | 40 | 0.054 |
| iteration 40 | 100% | 90.5% | 80.5% | 33 | 0.077 |
| iteration 60 | 100% | 89.5% | 80.5% | 32 | 0.132 |
| iteration 80 | 99% | 90.5% | 79.5% | 36 | 0.133 |

- **Training does not improve either.** The sampled policy's T3 training success over blocks of 10 iterations (about 900 T3 episodes each) was 80.5, 83.4, 77.9, 83.3, 83.8, 80.4, 83.9 and 82.8%, and the mean return stayed between 28.5 and 31.7.
- This time the policy moved: the KL to the imitation policy reached 0.13, four times r1's. Step size was therefore not what held r1 back.
- The reward does penalise collisions: −30 for any crash (`crash_vehicle_penalty`, `crash_object_penalty`, out of road), checked against MetaDrive's `reward_function`.
- No checkpoint beat the start, so none went onto the dev panels.

**Conclusion.** PPO fine-tuning of the throttle policy has not reduced T3 collisions, at either step size, in 6.5M + 4.1M steps.

## 2026-11-09 — one last T3 attempt (author): a teacher whose braking holds; d19 started

**Decision (author):** "One last T3 attempt", before qualifying by 14 November.

**Teacher brake hold** (`TacticalController(brake_hold=1.0)`, `tactical.BRAKE_HOLD_CONTROLLER` = YIELD_PD_CONTROLLER + `brake_hold`). It addresses the cause found on 2026-11-07, where the teacher's brake labels flip at their thresholds.
- Once the vehicle braked hard at its last step (last applied throttle ≤ −0.5), the emergency brake holds until the time to collision exceeds 2.5 + 1 = 3.5 s.
- Likewise, the predictive brake holds until the predicted conflict is more than 3 + 1 = 4 s away.
- The last applied throttle is what MetaDrive's observation reports as value 28 (`last_current_action[-1][1]`). Under DAgger it is the student's own last action, so the hold depends only on what the student observes.
- Tests (`tests/test_brake_hold.py`, real vehicle):
  - Observation value 28 equals (last applied throttle + 1) / 2.
  - Both holds apply only after hard braking, and only within 1 s past their thresholds.
  - The d16–d18 teacher has no hold, and the thresholds themselves are unchanged.

**The holding teacher on the dev panels**, against the PD teacher (YIELD_PD_CONTROLLER) that taught d16–d18:

| Teacher | T1 (499) | T2 (456) | T3 (405) |
|---|---|---|---|
| PD (d16–d18) | 100% | 98.0% (6 collisions, 3 stuck) | 95.6% (15 collisions, 3 stuck) |
| PD + brake hold (d19) | 100% | 97.1% (10 collisions, 3 stuck) | 96.5% (13 collisions, 1 stuck) |

- The differences (T3 +4 scenes, T2 −4) are within the run-to-run variation.
- Throttle change per step is 12–17% lower on every tier (T3 0.061 against 0.069).
- Speed is unchanged.

**d19** started at 13:29: d16's settings with the holding teacher, one change (no object list, no brake weight). `--check` ran end to end, and its configuration records `brake_hold: 1.0`.

    .venv\Scripts\python.exe -m scripts.pretrain_bc --name d19 --tier all --controller brake_hold --action e2e --rounds 12

- Expected duration 8–12 h (d16 7.2 h, d18 12 h).
- If the laptop is switched off, the same command continues after the last finished round.
- Then: its best round on the T3/T2/T1 dev panels against d16/d17 and the 94% requirement, and qualification attempt 3 with the author's OK.

**d19 interrupted and resumed.**
- The Claude app restarted at about 21:00 and closed d19's terminal.
- By then rounds 0–10 were finished and logged (round 10 at 20:44). Round 11's data had been collected (20:53) and was being fitted.
- `model_last.zip` and the log both stop at round 10. The run resumed at 21:04 with the same command ("resuming after round 10"): it collects round 11 again, then runs round 12.

Validation so far (200-scene panel, all scenes counted), next to d17 and d18 at the same rounds:

| Round | d19 T3 | d19 mean of T1/T2/T3 | d17 T3 | d18 T3 |
|---|---|---|---|---|
| 7 | 77.5% | 89.7% | 76.5% | 76.5% |
| 8 | 77.0% | 89.7% | 77.0% | 80.5% |
| 9 | 77.0% | 90.0% | 79.0% | 82.5% |
| 10 | 78.5% | 89.7% | 80.0% | 79.0% |

So far d19's validation is in the same range as d17 and d18. The dev panels decide.

## 2026-11-10 — d19 (brake-hold teacher): no gain; every T3 attempt ends at 86–89%

d19 finished at 00:20. Its best round, 12, was chosen on mean validation: 90.7%, with T3 validation 81.5%. Dev panels, `evaluate_controller --settings 0.3:off` (d19 round 12, sha256 `5bea06360e62…`):

| Driver | T1 (499) | T2 (456) | T3 (405) |
|---|---|---|---|
| **d19 r12** (brake-hold teacher) | 99.8% (1 collision) | 95.8% (18 collisions) | **88.1%** (46 collisions) |
| d18 r9 (object list) | 99.6% | 96.5% | 86.9% |
| d17 r11 (brake weight 3) | 99.6% (Wilson 0.986, crash 0.4%) | 97.1% (Wilson 0.952) | 89.4% |
| d16 r12 | 99.4% | 96.9% | 89.4% |
| brake-hold teacher | 100% | 97.1% | 96.5% |
| PD teacher | 100% | 98.0% | 95.6% |
| d13 r7 (rule-assisted; not end-to-end) | 100% | 97.6% | 93.1% |

- The hold did not carry over to the student. With the holding teacher, d19 is as far below it on T3 (8.4 points) as d16–d18 were below theirs.
- T2 is 1.3 points below d17 and T1 0.2 points above, both within the run-to-run variation.

**Where the end-to-end driver stands** after five attempts at the author's T3 requirement (≥ 94%):
- imitation with more inputs (d18), with a learnable brake teacher (d19), and with brake weighting (d17);
- PPO fine-tuning at two step sizes (r1, r2).

Every end-to-end driver reaches 86.9–89.4% on T3, 95.8–97.1% on T2 and 99.4–99.8% on T1. None meets 94% on T3. Only T1 meets the gate's numbers on the dev panel (≥ 98%, Wilson ≥ 0.96, crashes ≤ 2%); T2 is below the 98% success the gate requires.

**Qualification attempt 3** (author: "Yes, qualify d17").
- Started at 01:28 with d17 round 11 (`runs/driver/d17/model_best_bc.zip`, sha256 `ec548f5347f8…`, controller `{"end_to_end": true}`).
- New panels: seed 1003, 500 scenes per tier, tried in the order T3, T2, T1. The panel files were written before any episode ran.
- 8 workers (attempt 1 used 4 and took about 2 h).
- The run resumes in blocks of 20 scenes with the same command.

    .venv\Scripts\python.exe -m scripts.qualify --model runs\driver\d17\model_best_bc.zip --attempt 3 --workers 8

- Expected from the dev panels: T3 and T2 fail; T1 passes if d17 holds its dev-panel 99.6% (Wilson 0.986, crashes 0.4%) on the new panel.

**Attempt 3, T3: FAIL** (finished at 02:25; T2 is running).
- 344 of 382 reference-solvable scenes = **90.1%**, Wilson [0.866, 0.927]. Collisions or off-road on 8.9% (33 collisions, 1 off-road, 4 stuck).
- The gate needs ≥ 98%, Wilson ≥ 0.96 and crashes ≤ 2%.
- The fresh panel confirms the dev-panel estimate (89.4%): selecting d17 on the attempt-1 panels did not inflate it.
- Failures by event: obstacle 16, cut-in 15, lead brake 7. 24 of the 38 reproduced on replay.
- d17 also completed 69 of the 118 scenes that no reference completed. These are not counted by the gate.
- The author called 90% "pretty acceptable". The gate in DESIGN.md (≥ 98% / Wilson ≥ 0.96 / crashes ≤ 2%, first passing tier in the order T3, T2, T1) was declared before any qualification. Nothing was changed; the run continues with T2 and then T1.

**Attempt 3, T2: FAIL** (finished at 02:50; T1 is running).
- 440 of 455 reference-solvable scenes = **96.7%**, Wilson [0.946, 0.980]. Collisions or off-road on 3.3% (13 collisions, 2 off-road).
- The dev panel gave 97.1%. d17 also completed 25 of the 45 scenes no reference completed.
- The author's view before the result: "the test should be done on T2 if it succeeds". That is the declared tier rule; T2 did not pass, so the exam moved on to T1.

**Beginner's guide** (author's request): `docs/How_the_Driver_Learns_and_Is_Tested.pdf`, 12 pages, LaTeX (MiKTeX `pdflatex`, TikZ diagrams). It explains to a reader with no AI background:
- the simulator, scenes and tiers, and the 813 inputs and two outputs;
- what a neural network is, and d17's network;
- imitation of the teacher and DAgger;
- validation, the four separate sets of scenes, scoring and the gate (including the Wilson bound);
- the results so far, and the T3 attempts.

Every number comes from the run logs and the code. It reports attempt 3 with T1 still running, and will be rebuilt with the T1 result. The source and build script are in the session scratchpad; the PDF is not committed.

## 2026-11-10 — qualification attempt 3: T1 PASS; d17 is the frozen SUT

**T1: PASS** (result written at 03:07).
- 493 of 496 reference-solvable scenes = **99.4%**, Wilson [0.982, 0.998]. Collisions or off-road on 0.4% (2 off-road, 1 stuck, no collisions).
- Under the tier rule (T3 and T2 failed), T1 is the ODD. `scripts/qualify.py` froze d17 round 11:
  - `models/QUALIFIED.json`: tier T1, attempt 3, sha256 `ec548f5347f8…`, controller `{"end_to_end": true}`, 813 inputs;
  - `models/sut.zip`: same hash; `*.zip` is git-ignored, so the hash in QUALIFIED.json is the record.
- Attempt 3 overall: T3 90.1%, T2 96.7%, T1 99.4%. Each is within a point of the attempt-1 dev panels (89.4 / 97.1 / 99.6%).

**Failure replays do not reproduce, and that empties the "valid failure" count.**
- A valid failure must be avoidable and reproduce on one replay (DESIGN.md, `avtest/evaluate.py`). In attempt 3:

| Tier | Avoidable SUT failures | Reproduced on replay (valid) |
|---|---|---|
| T3 | 38 | 24 |
| T2 | 15 | 2 |
| T1 | 3 | 0 |

- This is the within-process non-repeatability found on 2026-11-07.
- On the frozen T1 driver, none of the qualification failures would count as discoveries. The adversary study (RQ1–RQ3) counts valid failures, so it depends on replays being repeatable.
- Whatever MetaDrive carries between episodes has to be found and reset, or each episode and its replay must run from an identical simulator state, before any comparison run.

## 2026-11-10 — episodes made repeatable: objects destroyed between episodes (environment v3)

**Cause.** MetaDrive recycles vehicles and objects between episodes (`clear_objects` keeps them for reuse unless `force_destroy`). The recycled bodies carry physics state into the next episode. Probe (`probe_repeat.py`, session scratchpad), frozen SUT, T1 attempt-3 row 18, driven, then row 106, then row 18 twice more, in one environment:
- **Recycling (as before):** the observations differ from step 1, and the ego from step 8 or 31 (1e-6 m), by up to 4.2 m.
- **`force_destroy=True`:** the ego's position at every step and every observation are identical across all three drives.
- **Fresh processes:** the first drive of the scene is identical in every process, with or without `force_destroy`. A destroyed-objects episode is therefore the same as that episode in a fresh process, whatever ran before.

**Change** (`avtest/sim.py`):
- `BASE_CONFIG` sets `force_destroy=True` for every environment: training, evaluation, qualification and the adversary study.
- `ENV_TAG` is now `traffic50-60-v3`, so `evaluate_controller` files from the recycling environment (v2) are never continued or mixed with v3 results.
- Cost: none measurable. 15 T2 episodes of the frozen SUT took 6.93 ms per step against 6.90 with recycling.

**Tests** (`tests/test_sim.py`):
- `test_episode_replays_identically` now requires the whole episode summary to be equal; it used to allow 1e-3 on the time-to-collision and edge margins.
- New: `test_an_episode_is_bit_identical_whatever_ran_before`. An IDM driver drives a T2 scene, then a T3 scene, then the T2 scene again; positions and observations must be equal at every step.
- With recycling switched back on, the same sequence differs by 6e-5 m and the observations differ, so the test catches the old behaviour.
- 80 tests pass (27 simulator tests, 53 others).

**The qualification failures from a clean state.**
- The 3 avoidable T1 failures of attempt 3 (rows 18 off-road, 106 off-road, 396 stuck) all succeed when the SUT drives them in v3. Each replay is identical to its first drive.
- These failures came from the state left by earlier episodes in the worker: d17 is marginal there, and a perturbation of 1e-10 m decided the outcome.
- The attempt-3 result stands as measured (v2, `QUALIFICATION.md`). In v3 every scene has one outcome per driver, so a replay always reproduces it. The adversary study counts failures that happen from a clean start.

## 2026-11-10 — search timing on T1 with the frozen SUT, before any comparison run

**Setup.** `time_search.py` (session scratchpad) calls `avtest.search.run` exactly as `scripts.run_search` does:
- the frozen SUT (`models/sut.zip`) on its qualified tier T1, environment v3, 4 workers (the RUNBOOK command's default, so batch 4);
- run seeds 7 and 8 (not the study's 101/202/303), in `runs/search_timing`, with no recordings;
- 48 evaluations per method. Each run was paused by a session deadline, then resumed with the same call.

Failure counts from these runs are not results. They are not used for anything.

**All four methods work end to end** with the end-to-end SUT. Every ledger has exactly evaluations 0–47 in order after the pause and resume:
- random paused after 40 evaluations;
- BO after 32;
- CMA-ES after 12;
- RL after 24, a full PPO update.

**Simulator time** per evaluation, 4 workers (SUT episode, plus replay and references when the SUT fails):

| Method | s per evaluation | SUT episode, mean s | Adversary's own time |
|---|---|---|---|
| random | 0.66 | 1.4 | 0 |
| CMA-ES | 0.44–0.59 | 1.2–1.5 | 0.1 s |
| BO | 0.84 | 2.3 | 0.9 s at 48 points |
| RL | 0.80–1.06 | 1.9–2.3 | 0.4–0.5 s |

**BO's own time grows with its data** (`bo_cost.py`: synthetic scores, one process). Per batch of 4 proposals:
- 0.3 s for the first 100 points;
- 3.0 s at 200–300;
- 5.5 s at 300–400;
- 9.1 s at 900–1,000, with single batches up to 42 s.

That totals 19.7 min per 1,000-evaluation run.

**Estimate per 1,000-evaluation run:**
- random about 11 min;
- CMA-ES about 9 min;
- BO about 14 min of simulation plus 20 min of its own;
- RL about 15–19 min.

That makes about 70 min per seed for the four methods, so the preregistered 3 seeds take about 3.5–4 h. A method that finds many failures costs more: each failure adds a replay and up to 3 reference episodes. With a 20% failure rate, simulation time roughly doubles, so a realistic range is 4–6 h for 3 seeds.

The budget was sized for "overnight sessions" (DESIGN.md). It may be revised only from measured timing, before any comparison run; that decision is the author's.

**Decision (author, 2026-11-10): 10 seeds per method instead of 3**, before any comparison run ("Yes, 10 seeds"). No study run exists yet: `runs/search` has not been created.
- Seeds 101, 202, …, 909, 1010, at 1,000 evaluations per run as before.
- Reason, from the measured timing above: one seed of the four methods takes about 70 min on T1. The frozen SUT's T1 failures are rare (the three from qualification do not occur from a clean start). With 3 seeds the intervals would be wide and each run would find few failures.
- Expected: about 12–20 h, in several resumable sessions. Runs are interleaved by seed, so an interrupted campaign always has complete matched seeds.

Changed:
- `scripts/run_search.py`: `SEEDS` is 101 × 1…10. The docstring now gives the actual method order (random, cmaes, bo, rl).
- `scripts/rq4.py`: imports the same `SEEDS`, one RQ4 comparison per search seed (300 + 300 evaluations each).
- `scripts/report.py`: the note on interval stability no longer says "3 seeds".
- `docs/DESIGN.md` (budgets, with the original plan and the reason for the revision; statistics), `docs/RUNBOOK.md` (step 3, with the measured times) and `README.md` (pipeline line 4).
- `tests/test_search.py`: 6 pass.

## 2026-11-11 — new deadline; the author's decision to train a pure-RL driver

**Deadline (author):** the project runs until **21 December 2026**, not the end of November.

**Decision (author, 2026-11-11):** dedicate all available time to training a driver by **pure reinforcement learning**: from random weights, by trial and error, with no imitation and no teacher.
- **Role:** the RL driver **replaces d17 as the SUT if it passes qualification**. That will be a new attempt (attempt 4) on new panels, with the same gate and the same tier rule (T3 → T2 → T1, first pass frozen). If it does not pass, d17 (qualified on T1, attempt 3) remains the SUT.
- **Order:** RL training first, and the adversary study near the end, on whichever driver is then the SUT. The study needs about 1–2 days of compute (40 runs, 12–20 h) plus RQ4 and the report, so RL training must stop early enough for qualification, the study and the write-up before 21 December.
- **Context:**
  - d17 was trained by imitation (DAgger) of a rule-based teacher, which is supervised learning, not reinforcement learning.
  - PPO was used before only on top of imitated drivers: d1–d2 got better at first and then worse; r1–r2 did not improve.
  - MetaDrive's bundled PPO expert, trained by MetaDrive's authors with pure RL, completed 52% of 48 random T2 scenes in the reference calibration (2026-10-31).

## 2026-11-11 — pure-RL pipeline built; run rl1 started

**Pipeline** (commit 30fdd36; 84 tests pass):
- `avtest/pure_rl.py`: `PureRLEnv`.
  - Inputs: the 813 values d17 sees, plus their change over 0.2 s (1,626).
  - Actions: steering and throttle/brake go straight to the car, clipped to [-1, 1], with no controller in between.
  - Scenes: every episode is a training-split scene of T1, T2 or T3 (equal shares), made easier by a difficulty curriculum. Traffic density and event intensity are scaled down; events start farther ahead and slower.
- `avtest/policy.py`: `PureRLModel`, a driver file holding the PPO policy and its observation normalisation. `SUTDriver` accepts it as an end-to-end driver and refuses it with a controller.
- `scripts/train_rl.py`:
  - PPO from random weights; 6 simulators; 3×512 networks for policy and value; observations and rewards normalised.
  - Difficulty 0.3 → 1 over the first 20M steps; learning rate 3e-4 → 3e-5 over 100M steps.
  - 1M-step chunks, resumable.
  - Validation every 2M steps, exactly as for d17 (the same 200-scene panel as T1, T2 and T3). `model_best.zip` keeps the best mean of the three tiers.
  - Settings: `runs/driver/rl1/config.json`.

**rl1:**
- **First session:** started 21:44. It ran alongside a pipeline check while the author's game used 3.8 GB, leaving 0.5 GB of RAM free. Stopped with STOP at 21:58, saved at 25,200 steps.
- **Fix** (commit 982e5cb): the training simulators (about 400 MB each) are closed while validation runs its own, then recreated. The resume step count is read from the saved model, because a STOP within a chunk is not in the log.
- **Check of the fix:** 23:10–23:15. It trained, validated, closed and recreated the simulators, then resumed, through 1,536 steps with no error. All training episodes ended "stuck" at a return of about −30, as expected from random weights. An earlier attempt of the check had been cut off by its own 15-minute time limit, not by an error.
- **Second session:** started 23:16 from 25,200 steps (`--hours 200`). No results yet. The first progress line comes at about 1M steps.

## 2026-11-12 — rl1 at 13M steps: stuck in a local optimum (brake and wait)

**State at 08:08:**
- 13,044,336 steps at about 450 steps/s, difficulty 0.72.
- Six validations (2M … 12M steps): all 0% on T1, T2 and T3.
- Training: success 0–0.1%, mean return −29.3 in every chunk, about 85% of episodes stuck.
- Policy std fell from 0.52 to 0.36.

**What the policy does:** replay of the 12M checkpoint on 10 training-like scenes.
- In most episodes it brakes fully from the start, so the car never moves and is stuck at exactly 10 s.
- Steering sits near full lock, which does not matter while the car stands still.
- In one episode it crept at about 2.5 km/h until the 150-s timeout.

**Cause, measured:** 12 training scenes (T1–T3, difficulty 0.69); discounted return with γ = 0.99, as PPO maximises it.

| Driver | Outcome | Discounted return |
|---|---|---|
| Brake and wait | stuck at 10 s | −11.1 |
| Beginner: throttle 0.3, random steering held 1 s | off-road after 8 s | −13.5 |
| Beginner: full throttle | off-road after 3.6 s | −20.6 |
| d17 | 12/12 success | +5.5 |

- The objective's best behaviour is right: d17 scores highest.
- From a beginner's position, though, every step towards driving lowers the return. A −30 penalty 10 s away costs less than one 4–8 s away, and progress (0.05 per metre) is too small to make up for it.
- Undiscounted totals rank the behaviours correctly; the discounted return does not, for a beginner.
- The reward was designed on 2026-11-01 for fine-tuning drivers that already drive (stopping "drive fast and crash"), not for learning from nothing.
- rl1 will not leave this optimum on its own: flat for 13M steps, with exploration shrinking.

## 2026-11-12 — rl1 stopped; new reward; rl2 with declared pilot criteria

**Decision (author, "Yes, stop and fix"):** stop rl1 and train rl2 with a reward a beginner can climb.

**rl1, final:**
- Stopped at 14:12 with STOP. It saved at 22,057,584 steps after finishing its 22M validation.
- All 11 validations (2M … 22M steps) were 0% on T1, T2 and T3. The training return stayed at −29.2 to −29.4 throughout, with difficulty reaching 1.0 at 20M.
- Files kept in `runs/driver/rl1`; `--reward rl1` reproduces it.

**New reward `progress`** (`avtest/pure_rl.py`, commit 7696fc6):

| Component | Value |
|---|---|
| Progress | 1 point per metre along the route, scaled by lane centring, counted up to 60 km/h |
| Collision or off-road | −10 |
| Stuck or timeout | −30 |
| Arriving | +20 |

`tests/test_pure_rl_reward.py` checks the ranking, from the curriculum's starting difficulty (0.3), on 6 training scenes. Measured, discounted with γ = 0.99:

| Reward | Brake | Slow beginner | Fast beginner | Creep (3 km/h) | Reckless (d17 steering, full throttle) | d17 |
|---|---|---|---|---|---|---|
| rl1 | −11.1 | −15.6 | −21.8 | +0.3 | −9.1 | +5.3 |
| progress, −30 for every failure | −11.5 | −9.1 | −16.8 | — | — | +71.8 |
| progress, −10 collision/off-road (adopted) | −11.5 | +1.6 | −2.0 | +5.6 | +44.0 | +71.8 |

- With −30 for every failure, the fast beginner still lost to braking. With the adopted reward, braking is the worst behaviour and d17 the best.
- Totals: d17 +326 > reckless +74 > brake −31.
- **Risk:** d1 (1 point per metre, −10 per crash, no speed cap) learned to drive fast and crash. Here progress stops paying above 60 km/h, and careful driving beats full throttle in the test. Collisions are a pilot criterion.
- Everything else is as in rl1: PPO, networks, curriculum 0.3 → 1 over 20M, learning rate, validation every 2M on the same panel.
- `scripts/train_rl.py --check` passed. 85 tests pass.

**Pilot criteria, declared before rl2 starts.** They are evaluated on rl2's own training-log rows for chunks 1–3, about 1M, 2M and 3M steps. All must pass; if any fails, the run is stopped and diagnosed, and the criteria are not rewritten.

| | Criterion | rl1 for comparison |
|---|---|---|
| C1, the trap is gone | stuck ≤ 30% of training episodes in chunk 3 | 84–85% |
| C2, it learns to drive | mean training route completion rises from chunk 1 to chunk 3 and is ≥ 15% in chunk 3 | about 2–4% in replays |
| C3, not "fast and crash" | collisions ≤ 20% of training episodes in chunk 3 | |

rl2 runs on after chunk 3 (no restart). The criteria are judged from those rows when the author next checks.

**rl2:**
- Started 14:26 from random weights: `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl2 --hours 200`, in a terminal tab.
- About 37 min per 1M-step chunk at rl1's speed, so chunk 3 should be logged after about 2 h.

## 2026-11-12 — rl2 pilot: C1 fails; rl2 stopped; diagnosis

**Verdict**, from rl2's training-log rows (chunk 3 logged at 16:34; chunks took 38, 37 and 53 min including the 2M validation):

| | Criterion | Chunks 1 → 2 → 3 | Result |
|---|---|---|---|
| C1 | stuck ≤ 30% in chunk 3 | 56% → 49% → **43%** (1,280 of 2,990) | **fails** |
| C2 | route completion rises, ≥ 15% in chunk 3 | 30% → 40% → 40% | passes |
| C3 | collisions ≤ 20% in chunk 3 | 6% → 12% → 16% (488 of 2,990) | passes |

- Training success: 10% → 18% → 15%. Validation at 2M steps: T1 8%, T2 8%, T3 2%.
- Off-road (not in C3): 24% of chunk 3's episodes.

**Stopped** (author, "Stop and diagnose"): STOP at 16:59; rl2 saved at 3,419,616 steps. Its files are kept in `runs/driver/rl2`.

**Diagnosis.** rl2's last policy (3.42M steps) was replayed with actions sampled as in training, on 120 training scenes: three scene seeds, 40 episodes each, at the curriculum difficulty of that moment (0.38). d17 drove the same 120 scenes. A rerun reproduced every rl2 outcome and episode length.

| | Success | Stuck | Off-road | Collision | Timeout |
|---|---|---|---|---|---|
| rl2 | 23 (19%) | 48 (40%) | 33 (28%) | 14 (12%) | 2 |
| d17 | 118 (98%) | 0 | 0 | 2 | 0 |

- rl2's 40% stuck matches its training log (43%). d17 completes 46 of rl2's 48 stuck scenes, so these scenes are solvable.
- rl2 stops by braking: throttle is below −0.1 in 84% of the last 10 s. It reaches a median 31 km/h and stops a median 20 s into the episode.
- Stuck by event: obstacle 28 of 49 episodes, cut-in 11 of 27, lead brake 9 of 44.
- Where rl2 stops, measured along the route to the event object (the warning triangle for an obstacle):

| Situation when stuck | Episodes |
|---|---|
| Behind the event object in its own lane, within 25 m (needs a lane change) | 5 |
| Event object within 25 m, in another lane | 11 |
| Event object more than 25 m ahead (obstacle 35–113 m; event vehicle 28–185 m, moving away or holding) | 28 |
| Never moved | 2 |
| Event vehicle already gone | 2 |

- **In 43 of 48 stuck episodes, nothing blocked rl2's lane within 25 m.** rl2 stops once an event object is in view, whether or not it is in the way.
- **Side effect of the scenario design:** the event vehicle escorts the ego at the ego's speed until the trigger, then takes the ego's speed plus −4 to +2 m/s. A slow ego therefore gets a slow event vehicle: 1.7–11 km/h in the stuck cut-in and lead-brake episodes. A lead vehicle stays stopped when the ego is slower than the relative speed. This is intended, since every driver meets the same geometry relative to itself; d17, at 60 km/h, never sees it.

**Why it is not the reward, unlike rl1.** At the moment rl2 stops, the reward favours driving on:
- Driving on at 30 km/h earns about 0.8 point per step, about 25 points in 3 s, more than a crash costs (−10).
- A stop costs −30 after 10 s, which is −11 discounted.

So stopping for an object in another lane, or 50 m away, is never the reward's optimum. It is a behaviour the policy learned and had not unlearned by 3.4M steps.

A likely explanation, **not measured**: rl2 crashes or leaves the road in most episodes in which it reaches an event object (28% off-road, 12% collision in the replays). States near event objects therefore have low value under its own policy, and staying away from them by braking gets reinforced.

Stuck was falling, but the action noise is shrinking (std 0.43 → 0.38 → 0.33), so less and less exploration is left to unlearn it. The criterion is not moved, and rl2 is not resumed under a new one.

Probe scripts are in the session scratchpad (`probe_rl2.py`, `analyse_probe.py`); they are not part of the repository.

## 2026-11-12 — rl3: a cost for standing still on a clear path; declared pilot criteria

**Decision (author, "Yes, build rl3"):** one change from rl2, aimed at its largest stuck class (stops with nothing in the way).

**Reward `progress_stall`** (`avtest/pure_rl.py`): rl2's `progress` reward plus a standstill cost.
- **The cost:** 0.3 per step while the ego is below 2 km/h and nothing is in its path within 25 m along its route.
- **Why 0.3:** it is the stuck penalty (30) spread over the stuck window (100 steps), paid as the stop lasts instead of after it. It was not tuned.
- **What counts as "in the path":** the emergency-braking layer's tested route-based check (`TacticalController.time_to_collision`). An object counts if it overlaps the ego's footprint along the route; on a curve, an object in the lane ahead counts and one in the next lane does not.
- **Waiting is unchanged:** waiting behind something in the path costs nothing extra (still −30 when stuck), so ramming gains nothing over rl2's reward.
- rl2's `progress` and rl1's reward stay selectable with `--reward`.

**Measured ranking** (`tests/test_pure_rl_reward.py`): 6 training scenes at difficulty 0.3, discounted with γ = 0.99, total in brackets. Two drivers are new:
- **shy:** d17's steering at 30 km/h; once the event object is within 50 m along the route, in any lane, it brakes and stays stopped. This is rl2's stuck behaviour.
- **blind:** the same, but it never stops for events.

| Driver | `progress` (rl2) | `progress_stall` (rl3) |
|---|---|---|
| Brake | −11.4 (−31) | −29.9 (−59) |
| Slow beginner | +1.6 | −0.2 |
| Fast beginner | −2.0 | −2.3 |
| Creep (3 km/h) | +5.6 (+59) | −6.0 (−91) |
| **Shy** | **−2.1** (−15) | **−18.2** (−44) |
| **Blind** | +61.7 (+277) | +61.2 (+276) |
| Reckless | +44.0 (+74) | +43.5 (+73) |
| d17 | +71.8 (+327) | +71.2 (+326) |

- **This confirms the diagnosis:** under rl2's reward, shy already scored far below blind (−2.1 against +61.7). Stopping for an event object was never the reward's optimum; rl2 learned it anyway.
- **What the new reward changes:** shy falls below both beginners, so a stop on a clear path is now worse than driving badly. Every driver that moves keeps its score within 0.6.
- **Creep:** it pays the cost whenever its 3 km/h hold dips below 2 km/h.
- **The test now asserts** the earlier rankings under `progress_stall`, plus shy < blind.
- **A new test** checks the cost itself on a straight road with an obstacle in the ego's lane:
  - braking from the start, with the triangle about 56 m away, costs 0.3 every step;
  - driving up and waiting behind the triangle costs nothing while waiting.
- **Everything else is as in rl2:** PPO, networks, curriculum, learning rate, validation.
- **Checks:** `scripts/train_rl.py --name rl3 --check` passed; a stuck episode returns about −60 (standstill cost plus stuck penalty). 86 tests pass.

**Pilot criteria for rl3, declared before it starts.**
- **When:** judged on rl3's own training-log rows for chunks 1–3 (about 1M, 2M and 3M steps).
- **Rule:** all must pass. If any fails, the run is stopped and diagnosed, and the criteria are not rewritten.
- **C1–C3:** rl2's, unchanged.
- **C4 (new):** covers the new reward's risk of leaving the road rather than stopping.

| | Criterion | rl2, chunk 3 |
|---|---|---|
| C1 | stuck ≤ 30% of training episodes in chunk 3 | 43% |
| C2 | mean training route completion rises from chunk 1 to chunk 3 and is ≥ 15% in chunk 3 | 30% → 40% |
| C3 | collisions ≤ 20% of training episodes in chunk 3 | 16% |
| C4 | off-road ≤ 30% of training episodes in chunk 3 | 24% |

rl3 runs on after chunk 3 and is judged when the author next checks.

**rl3:**
- Started 17:28 from random weights: `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl3 --hours 200`, in a terminal tab. `config.json` records `"reward": "progress_stall"`.
- Chunks took 37–53 min in rl2, so chunk 3 should be logged about 2–2.5 h after the start.

## 2026-11-12 — rl3 pilot: C3 and C4 fail; rl3 stopped; diagnosis

**Verdict**, from rl3's training-log rows (chunk 3 logged at 19:46):

| | Criterion | Chunks 1 → 2 → 3 | Result |
|---|---|---|---|
| C1 | stuck ≤ 30% in chunk 3 | 39% → 28% → **27%** (978 of 3,638) | passes |
| C2 | route completion rises, ≥ 15% in chunk 3 | 31% → 38% → 44% | passes |
| C3 | collisions ≤ 20% in chunk 3 | 13% → 26% → **21.6%** (785 of 3,638) | **fails** |
| C4 | off-road ≤ 30% in chunk 3 | 36% → 34% → **31.1%** (1,131 of 3,638) | **fails** |

- Training success: 10% → 12% → 20% (rl2: 15% in chunk 3). Validation at 2M steps: T1 8.5%, T2 10.5%, T3 1.5%.
- The standstill cost did what it was for (stuck 27% against rl2's 43%), and part of the difference became collisions and off-road.

**Stopped** (author, "Stop and diagnose"): STOP at 20:08; rl3 saved at 3,504,816 steps. Its files are kept in `runs/driver/rl3`.

**Diagnosis.** rl3's last policy was replayed on the 120 training scenes used for rl2 (difficulty 0.38), with actions sampled as in training and again without action noise. rl2's last policy was replayed on the same scenes.

| | Success | Stuck | Off-road | Collision | Timeout |
|---|---|---|---|---|---|
| rl2, sampled | 23 | 48 | 33 | 14 | 2 |
| rl3, sampled | 33 | 39 | 27 | 21 | 0 |
| rl3, no action noise | 31 | 34 | 31 | 24 | 0 |

- **The action noise is not the cause.** Without it rl3 fails as often and in the same ways. The noise is large (std 0.23 of full lock on steering, 0.33 on throttle), but the policy's own choices are the problem.
- **Steering chatter.** Without noise, above 10 km/h, rl3 changes its steering by 0.39 of full lock per 0.1 s step on average. The change exceeds 0.3 in 51% of steps, and the steering reverses with such a change in 31% of steps (rl2: 0.37, 47%, 31%). On a straight road at 50 km/h a trace shows +0.71, −0.06, −0.48, +0.25, −0.77, −0.90, +0.91. The car stays in its lane only while the swings cancel.
- **Off-road** (rl3, sampled: 27): 16 on the first, straight block, at a median 19 km/h. Without noise: 19 of 31.
- **Collisions** (rl3, sampled: 21): 12 into the braking lead vehicle from behind and 9 into an obstacle's warning triangle. Median speed 2 s before impact: 39 km/h.
- **Neither run ever passes an obstacle.** Obstacle scenes: rl2 0 of 49 succeed; rl3 0 of 49 (33 stuck, 9 collision, 7 off-road), also 0 of 49 without noise. d17 completes all 49.
  - With the obstacle in another lane (32 scenes), where no lane change is needed: rl3 is stuck in 26, off-road in 5 and collides in 1.
  - With the obstacle in its own lane, traces show rl3 driving into the triangle at 38–40 km/h without braking or steering away, while its own value estimate falls as the gap closes (2.05 at 85 m, 0.66 at 5 m).
- **The stop is a dead end.** Beside an obstacle in another lane, rl3 sits braking (throttle −0.4 to −0.6), pays the standstill cost every step and estimates a negative value. In 26 of its 39 stuck replays it paid that cost for the whole last 10 s. One random step of throttle changes nothing, so the stop is not unlearned from there.
- **A suspected loophole is not there:** waiting behind an object is free under `progress_stall`, but rl3 moved into the obstacle's lane in only 3 of 32 scenes.

Probe scripts (`probe_crash.py`, `analyse_crash.py`, `trace_rl3.py`, `chatter.py`) are in the session scratchpad.

## 2026-11-12 — Review of the pure-RL pipeline; lesson curriculum for rl4 (logged 2026-11-13)

**Decision (author):** "analyse the full RL training scripts and improve them if need be", then "conceptualize a foolproof training pipeline for a full RL driver and let me train it". The author starts and follows rl4. No training run was made with the new pipeline.

**Checked and left unchanged:**
- The driver file normalises its input exactly as training did, and its frame history restarts every episode (both tested).
- Resuming reads the step count from the model file. Simulators are replaced after each validation.
- PPO settings, networks, learning-rate schedule and validation.
- Input scaling: 329 of the 813 change inputs have a standard deviation below 0.01, so normalisation amplifies them about 100 times, as it does for d17. This makes the policy sensitive to small changes; it is a possible contributor to the chatter and was not changed.

**Found and changed:**

| Finding (rl1–rl3) | Change |
|---|---|
| Steering chatter: 0.39 of full lock per step, reversing in 31% of steps | Steering moves at most 0.1 of full lock per 0.1 s step, about 40° of road-wheel angle per second. The limit is part of the driver: applied in training and saved in every driver file (`avtest.policy.slew`, `steer_rate`). |
| No obstacle ever passed (0 of 49 scenes, rl2 and rl3) | Reward `progress_pass`: while a stopped vehicle or object blocks the ego's lane within 60 m and a neighbouring lane is free, each metre sideways towards that lane pays 3 points and each metre back costs 3. |
| A timeout's −30 was softened: PPO added the value of the state after the time limit | With `progress_pass`, a timeout ends the episode as a failure. |
| Every kind of scene from the first step, made easier by a schedule of step counts | Lessons with gates (below). |
| Each diagnosis needed replays | The training log records outcomes per lesson and per event and the mean steering change per step; the progress line shows the lesson, its gate and the failure shares. |
| Runs had to be watched and judged by hand | The session ends by itself on a stalled lesson or a validation plateau. |

**Lessons** (`avtest.pure_rl.LESSONS`, `scripts/train_rl.py`):

| # | Lesson | Scenes | Gate |
|---|---|---|---|
| 1 | road | no traffic, no event | 80% |
| 2 | traffic | the tier's traffic, no event | 80% |
| 3 | obstacle_beside | broken-down car in another lane | 70% |
| 4 | obstacle_ahead | broken-down car in the ego's lane | 70% |
| 5 | lead_brake | braking lead vehicle | 70% |
| 6 | cut_in | cut-in (T2 and T3 scenes; T1 has none) | 70% |
| 7 | full | the scene distribution of validation and qualification | none |

- **Mix:** 70% of episodes come from the current lesson and 30% from earlier ones.
- **Gate:** training moves on when the driver succeeded in the gate's share of its last 400 episodes of the current lesson. Success is measured in training, with action noise.
- **Difficulty:** every lesson uses the full parameter ranges; the step-count schedule is not used.
- **Validation** (200 scenes as T1, T2 and T3) runs in the last lesson only. Before that, `driver_last.zip` is saved every chunk for `scripts.watch_driver`.
- **Stop rules:** the session ends when a lesson is not passed within 20 chunks ("stalled"), or when the best validation mean is 10 validations old ("plateau"). `--no-stop` turns both off.
- **State** is kept in `runs/driver/<name>/curriculum.json`; the same command resumes.

**Criteria declared before the run:** the gates and the two patience values, recorded in `config.json`. They replace the 3M-step pilot criteria: the run is judged lesson by lesson, by the script.

**Measured ranking under `progress_pass`** (6 scenes, discounted): brake −29.9, slow beginner −0.0, fast beginner −2.3, creep −5.7, shy −18.1, blind +62.0, reckless +43.8, d17 +71.6. The order is the same as under `progress_stall`.

**Verification:**
- 93 tests pass. New tests cover the steering limit (training environment and driver file), the passing hint (d17 earns 2–8 points for its lane change, waiting earns nothing), each lesson's scenes, the gate and the stop rules.
- `scripts/train_rl.py --name rl4v --check` passed a lesson gate, validated and saved. A random policy's mean steering change was 0.09 per step, under the 0.1 limit.

**Not verified:** learning. Whether each gate can be reached is unknown until rl4 runs. Several changes are made at once, so rl4's result cannot be attributed to one of them; the per-lesson log shows where it stalls.

**Caveat on "pure":** the lessons and the passing hint use the simulator's knowledge of the scene (which lane is blocked, which kind of scene to draw). The driver still learns by trial and error, without a teacher's actions.

**Command for rl4** (started by the author): `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl4 --hours 200`

rl1–rl3 stay reproducible with `--curriculum steps --steer-rate 0 --reward <rl1 | progress | progress_stall>`.

## 2026-11-14 — rl4 held at the traffic lesson; diagnosis; rl5 (T1 first, standstill cost by brake pressure)

**rl4** (started by the author on 2026-11-13; lessons, `progress_pass`, T1–T3):
- The road lesson was passed at 607,704 steps.
- The traffic lesson has not been passed in 19 chunks (19M steps). Its window success went 49% → 66% in the first two chunks, then stayed at 57–68%; the author reported 73% at about 12:30 (gate 80%).
- Chunk 19, traffic episodes: success 67%, stuck 19%, off-road 14%, collisions 0%.
- The mean steering change is 0.098 per step in every chunk, so the 0.1 limit is reached on almost every step.

**Diagnosis** (12:40–12:50). rl4's latest saved policy was replayed in the traffic lesson: 90 episodes without action noise and 90 with it, about a third of them road review.

| | Road, no noise | Road, noise | Traffic, no noise | Traffic, noise |
|---|---|---|---|---|
| Episodes | 32 | 32 | 58 | 58 |
| Success | 91% | 91% | 74% | 71% |
| Stuck | 0% | 0% | 16% | 21% |
| Off-road | 9% | 9% | 9% | 9% |
| Success on T1 | 9/9 | 9/9 | 17/18 | 16/18 |
| Success on T2 | 12/13 | 13/13 | 16/20 | 16/20 |
| Success on T3 | 8/10 | 7/10 | 10/20 | 9/20 |

- **Action noise is not the cause:** results with and without it are the same.
- **T3 holds the lesson back:** half of its traffic scenes fail. T1 is at about 90%.
- **Stuck** (21 of the 116 traffic episodes, all on T2 or T3):
  - in 19, rl4 paid the standstill cost for more than 80% of its last 10 s;
  - in 16, nothing was in its path within 60 m;
  - 4 never left the start, and most of the others stopped on the first block or a ramp.
- **Steering:** the change per step is 0.098 without noise too. The policy still asks for alternating steering, and the limit turns it into a dither of 0.1. Not changed.
- **Not determined:** what rl4 stops for. MetaDrive's traffic is in "Trigger" mode: a block's vehicles stand still until the ego reaches the road before that block. Stationary vehicles ahead may be the trigger for the stop; this was not traced.

**Why the stop persists (reasoning, not measured).** With the brake held and a flat standstill cost, braking a little less changes nothing: the car still stands and pays the same. PPO gets no direction out of the stop. rl2, rl3 and rl4 all show it.

**Changes for rl5:**
- **Reward `progress_go`:** `progress_pass` with a standstill cost that grows with brake pressure: 0.3 per step with the brake released, 0.6 fully applied. Releasing the brake pays at once, until the car rolls and progress pays.
- **`--tiers`:** rl5 trains on T1 alone. T1 is the tier d17 is qualified on, and rl4 already drives its traffic scenes at about 90%; the unknown is the obstacle lessons, which rl4 never reached. The best checkpoint is now chosen on the tiers trained. Qualification still tries T3, then T2, then T1; a T1-trained driver can only pass T1.
- With T1 alone, the cut-in lesson draws T1's own scenes (T1 has no cut-in).

**Verification:**
- The 14 pure-RL tests pass, including the driver ranking under `progress_go` and a new test: standing still with a clear path costs 0.3, 0.45 and 0.6 per step with the brake released, half and fully applied.
- `scripts/train_rl.py --name rl5v --tiers T1 --check` passes.
- The full suite was not rerun; only `avtest/pure_rl.py`, `scripts/train_rl.py` and the reward test changed since the 93-test run.

**Not verified:** that the new cost removes the stop, and that the obstacle lessons can be learned.

**Command for rl5** (started by the author): `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl5 --tiers T1 --hours 200`

rl4 resumes with `--reward progress_pass` added to its command.

## 2026-11-14 — rl5 stopped; the policy commands full lock in alternation; rl6: the network decides, a controller steers

**rl5** (T1, `progress_go`; started and stopped by the author, keyboard interrupt after the 4M-step chunk):
- Road lesson passed at 340,302 steps, traffic lesson at 1,805,904.
- Obstacle-beside lesson: 0% success in about 8,000 episodes over 2.2M steps. Stuck fell 66% → 36% → 19% by chunk while collisions rose 12% → 28% → 43%, so the brake-pressure cost removed the stop.
- **Replays without action noise** (36 episodes): 31 collisions. The car stays a full lane from the parked car until about 1 s before the end, then moves 1–2 m towards it and hits it. The passing hint was inactive in almost all.
- **Step traces of 4 collisions:** the steering command is +1.00 or −1.00 on nearly every step. The 0.1 rate limit averages the flips into a steady angle. Beside the triangle and the parked car, several commands in a row go the same way (applied steering +0.21, +0.41, +0.61), the heading swings 10–23° within a second, and the car turns into the parked car at about 30 km/h.
- So the rate limit hid the chatter and did not remove it. Reading (not tested): a close object changes many inputs at once, and a policy that steers by alternating extremes has no fine control to absorb it.

**Decision (author):** "redo the architecture, use one that you're most certain will work".

**rl6 architecture** (`--controller`, default `yield`):
- The network's outputs are a lane command (left / keep / right of the current lane) and throttle/brake.
- `TacticalController` with `YIELD_CONTROLLER` (d13's) turns them into steering and throttle: lane keeping, emergency braking, lane-change guards.
- The driver file records the controller, and `SUTDriver` drives it as it drove d8–d13. A `PureRLModel` is now accepted with or without a controller.
- PPO from random weights, lessons, gates, stop rules and `progress_go` are unchanged. T1 first.
- **Why:** rl1–rl5 never got past steering. With a lane command, passing an obstacle is one decision that exploration can find. The split is the one that took the imitation drivers' off-road from 40% to 0–1% (2026-11-01), and this controller's teacher scored 99.8% on the T1 development panel (2026-11-05).
- **What is given up:** the driver is not end to end. It learns by trial and error without a teacher's actions, but rules steer and brake in emergencies. `--controller none` keeps rl1–rl5's end-to-end driver.

**Verification:** 95 tests pass, including two new ones: a driver file with a controller drives through it, and in the training environment a lane command changes lane while "keep" holds it. `scripts/train_rl.py --name rl6v --tiers T1 --check` passes.

**To watch:** in the check, a random policy's mean steering change was 0.45–0.59 per step: it flips the lane command every step while almost standing still. It should fall as the command settles.

**Not verified:** learning with this architecture.

**Command for rl6** (started by the author): `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl6 --tiers T1 --hours 200`

Earlier runs resume with `--controller none` added (rl5: plus `--steer-rate 0.1`; rl4: plus `--steer-rate 0.1 --reward progress_pass`).

## 2026-11-15 — rl6 stopped; review of rl1–rl6 (logged 2026-11-19)

**rl6 stopped** (author, "stop it for now, I don't think it's going to improve"): STOP at 12:04; rl6 saved at 10,162,320 steps.

| Lesson | Result |
|---|---|
| road | passed at 259,110 steps |
| traffic | passed at 411,606 steps |
| obstacle_beside | passed at 4,368,072 steps (rl5: 0% in 2.2M steps) |
| obstacle_ahead | window success 47–52% in 5 chunks (gate 70%); stuck 40–44%, collisions 2–4%, off-road 3–7% |

- The mean steering change per step fell from 0.16 to 0.04.
- Training ran at about 150 steps/s, against about 380 for the end-to-end runs. The cause was not measured; the controller's per-step checks are the likely one.
- **Not diagnosed:** why rl6 stays stuck behind an obstacle in its own lane. It may never command the lane change, or it may command it and the controller hold it back. The emergency-braking layer brakes fully when time to collision is below 2.5 s, so close behind the obstacle it allows only about 2 m/s of closing speed while pulling out.

**Review of rl1–rl6 (2026-11-11 to 2026-11-15).**

| Run | Change | Outcome |
|---|---|---|
| rl1 | evaluation reward | braked until "stuck" (reward trap) |
| rl2 | progress reward | stopped once an event object came into view |
| rl3 | + standstill cost on a clear path | stopped less; steering chatter; no obstacle passed |
| rl4 | lessons, steering rate limit, passing hint, terminal timeout | road passed; held at T1–T3 traffic |
| rl5 | T1 only; standstill cost by brake pressure | traffic passed; 0% beside obstacles, swerved into them |
| rl6 | the network decides, d13's controller steers | three lessons passed; 50% with an obstacle in its own lane |

**Lessons:**
- **The project had already learned the fix.** "Don't make the network learn what a classical method does well" was logged for the imitation drivers on 2026-11-01 (steering copied by a network weaved off the road; with the controller, off-road fell from 40% to 0–1%). Pure end-to-end RL re-tested it over five runs and about four days. rl6, which applied it, was the first run to pass an obstacle lesson.
- **A metric sitting at a constraint is a finding.** rl4's and rl5's mean steering change was 0.098 against a 0.1 limit in every chunk, from the first one. The limit was hiding full-lock commands in alternation, and that was only seen in rl5's step traces.
- **Fixes aimed at symptoms moved the failure without removing it.** The standstill costs turned stops into collisions (rl3, rl5); the rate limit turned chatter into dither. Each diagnosis was right about the symptom; the cause was the steering, two layers down.
- **Gates need a reference.** The 80% traffic gate over T1–T3 was set without measuring a reference driver per lesson, and rl4 spent 18M steps below it, held back by T3 scenes. Before a run, drive d17 (or the teacher) through each lesson to see what its gate can be.
- **Several changes at once** (rl4: five) gave a run whose result cannot be attributed, as its log entry said in advance.
- **What worked:** traces of single episodes step by step, replays with and without action noise, a check of a suspected loophole before acting on it (refuted for rl3), training logs per lesson and per event, and stop rules that end a run instead of waiting for someone to judge it.

## 2026-11-19 — Why rl6 is held at 50% behind an obstacle in its own lane

rl6's last policy was replayed on 60 episodes of the obstacle_ahead lesson (T1): 30 without action noise, 30 with it. Each step recorded the policy's lane command and throttle, and what the controller did with them.

| | Success | Stuck | Off-road |
|---|---|---|---|
| No action noise | 16 | 13 | 1 |
| With action noise | 15 | 14 | 1 |

**Cause.** In 25 of the 27 stuck episodes, the ego is in the leftmost lane and the policy commands "left" for the whole approach, from about 80 m before the triangle. There is no lane to the left. The controller keeps the current lane when the commanded side does not exist, so the car drives on towards the obstacle.
- **The controller refused nothing:** the lane-change guard intervened in 0% of steps, and a free lane on the right existed in 100% of them.
- **The emergency-braking layer** stops the car about 1.5 m behind the triangle and then holds it there: the gap stays below its 1.5 m hold distance, so it brakes fully whenever the car creeps forward. The policy keeps asking for full throttle (median +1.0); the applied throttle is −0.4 on average.
- **The other 2 stuck episodes** stopped after passing the obstacle.

**Reading.** The policy learned "obstacle ahead → command left". That succeeds whenever the ego is not in the leftmost lane: half of the starts on two-lane roads and two thirds on three-lane roads. This is consistent with the 47–52% plateau; start lanes were not recorded.
- **Why exploration cannot fix it:** the policy's lane command sits at +1 with an action-noise std of about 0.28, so a command below −0.3 ("right") is about 4.6 standard deviations away and is practically never tried.
- **Why there is no signal:** the controller's silent fallback to "keep" gives no feedback that the command was impossible.
- **Why this did not affect d8–d13:** the imitation drivers learned from the teacher's labels, which never asked for a lane that does not exist.

Script: `trace_rl6.py` in the session scratchpad.

## 2026-11-19 — rl7: the lane command turns to the side that exists; continued from rl6

**Decision (author):** "Yes, build rl7". One change from rl6, and the run continues from rl6's weights instead of from scratch.

**Change: `OTHER_SIDE_CONTROLLER`** (`avtest/tactical.py`, `--controller yield_other`, the new default). It is `YIELD_CONTROLLER` with `other_side`:
- A lane command towards a side with no lane becomes a command to the other side, if a lane exists there (`TacticalController.resolve_side`). The lane-change guards then check that lane.
- So "left" in the leftmost lane means "right", and the reverse. Everywhere else commands are unchanged.
- With an obstacle ahead in the ego's lane, the guard still refuses a change back into the blocked lane.
- rl6's habit of commanding "left" behind an obstacle now succeeds from any lane.
- `--controller yield` keeps rl6's behaviour; resuming rl6 needs it.

**Continued from rl6** (`--init rl6`, new in `scripts/train_rl.py`):
- The new run starts from rl6's weights and observation statistics at 10,162,320 steps, and from its lesson (obstacle_ahead). The lesson's chunk count restarts at 0.
- `config.json` records `"init": "rl6"`.
- rl7 is therefore not a run from random weights. Its first 10.16M steps are rl6's, trained with `YIELD_CONTROLLER`.

**Verification:**
- Tests for the fallback: unit cases (each edge lane, middle lanes, "keep", one-lane roads, off the route, the option off), a simulator test (on a two-lane road a command towards the missing side changes lane with the option and keeps the lane without it), and a test of `--init`.
- `scripts/train_rl.py --name rl7 --tiers T1 --init rl6 --check` resumed at 10,162,320 steps on obstacle_ahead, and its driver file records `other_side`.
- The 14 pure-RL tests pass. The full suite was started and then stopped at the author's request ("don't run anything now"), so it was not rerun. The fallback is off in every other controller and returns before reading the vehicle, so drivers d8–d19 are not expected to change.

**Not verified:** that rl7 passes the obstacle_ahead gate (70%), and anything about the remaining lessons (lead_brake, cut_in, full).

**Command for rl7**: `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl7 --tiers T1 --init rl6 --hours 200`. At the author's request it starts by itself at 00:00 on 2026-11-20, without the Claude app: a one-time Windows scheduled task, "rl7 training" (runs as the logged-on user; no time limit; wakes the computer; starts late if the time was missed), runs `runs/driver/rl7_start.cmd`, which opens a console window titled "rl7 pure RL".

## 2026-11-20 — rl7 overnight: all lessons passed; validation T1 75.0%; paused

rl7 started at 00:00 from the scheduled task. The author asked for it to be paused at 07:44 ("pause it"): STOP, saved at 16,497,552 steps.

**Lessons passed** (step counts are rl7's, which start at rl6's 10,162,320):

| Lesson | Passed at |
|---|---|
| obstacle_ahead | 10,480,248 (rl6 had been held at about 50% for 5.8M steps) |
| lead_brake | 10,710,066 |
| cut_in | 12,741,162 |
| full | in training since then |

T1 has no cut-in, so the cut_in lesson drew T1's own scenes.

**Full lesson** (training episodes; validation on the 200-scene T1 panel):

| Steps | Success | Off-road | Collision | Stuck | Validation T1 |
|---|---|---|---|---|---|
| 13.17M | 67% | 22% | 6% | 5% | |
| 14.17M | 70% | 17% | 6% | 6% | 68.5% |
| 15.17M | 70% | 17% | 6% | 6% | |
| 16.17M | 76% | 15% | 5% | 4% | 75.0% |

- `model_best.zip` is the 16.17M checkpoint (75.0%).
- Off-road is now the largest failure.
- The qualification gate is 98% with a Wilson lower bound of at least 0.96, so rl7 is not near it.

**Resume:** `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl7 --tiers T1 --init rl6 --hours 200`. The STOP file has been removed; the scheduled task ran once and does not run again.

## 2026-11-21 — rl7 drifting down after 19.5M; stopped; rl7ft fine-tunes its best checkpoint at a fixed low learning rate

**rl7 after the pause** (resumed by the author; full lesson, T1):

| Steps | Training success | Off-road | Validation T1 |
|---|---|---|---|
| 17.50M | 77% | 14% | |
| 19.50M | 78% | 13% | **80.5%** (best) |
| 21.50M | 78% | 13% | 73.0% |
| 23.51M | 77% | 16% | 69.5% |
| 25.51M | 74% | 18% | 74.0% |
| 27.51M | | | 70.0% |

- The drop is larger than the panel's noise (about ±3 points on 200 scenes). Training success fell with it, over about 3,000 episodes per chunk, while off-road rose from 13% to 18%. Collisions and stuck stayed at 3–6%.
- **Cause not measured.** The learning rate was still about 2.3e-4, because the schedule reaches 3e-5 only at 100M steps.

**Decision (author):** "Yes, stop and fine-tune". rl7 was stopped at 18:44 after its 27.5M validation; its files are kept.

**rl7ft:**
- `--init rl7 --init-model best --lr 3e-5`. It starts from rl7's best checkpoint (19,501,968 steps, 80.5% on T1), with that checkpoint's optimizer state and observation normalisation. The reward normalisation, which checkpoints do not keep, comes from rl7's last state.
- The learning rate is fixed at 3e-5, the end of the normal schedule. Everything else is as in rl7.
- **New in `scripts/train_rl.py`:** `--init-model {last,best}` and `--lr`.
- **Tests:** a new test checks that the new run takes the checkpoint's weights and observation statistics and rl7's reward statistics, and that the result loads as training loads it. The 20 pure-RL tests pass.
- **Pipeline check:** `--check` started at 19,501,968 steps on the full lesson and ran a validation.

**Judged by:** the validation on T1 against 80.5%. The plateau rule ends the run when its best is 10 validations old.

**Not verified:** that a lower learning rate stops the drift or improves on 80.5%.

**Command:** `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl7ft --tiers T1 --init rl7 --init-model best --lr 3e-5 --hours 200`. It was started in its own console window (`runs/driver/rl7ft_start.cmd`), so it does not depend on the Claude app.

## 2026-11-23 — rl7ft: first results; paused

**Paused** (author, "pause it and analyse progress"): STOP at 18:04; rl7ft saved at 22,390,512 steps.
- rl7ft was launched on 2026-11-21 at 18:54, but its first training chunk is logged only on 2026-11-23 at 16:12. The cause of the gap is not known; most likely the computer was asleep or the run was not running.
- In effect it trained for about 3 hours: 2 logged chunks and part of a third.

**Training** (full lesson, T1, actions sampled with noise):

| | rl7, 18.5–19.5M | rl7ft, 20.5M | rl7ft, 21.5M |
|---|---|---|---|
| Success | 77–78% | 83.2% | 83.9% |
| Off-road | 13–14% | 9.7% | 10.3% |
| Collision | 4–5% | 1.9% | 1.8% |
| Stuck | 4–6% | 5.2% | 4.1% |
| Action noise std | 0.17 | 0.157 | 0.148 |

The action noise is about the same, so it does not explain the gain. PPO's updates are small at 3e-5: approximate KL 0.022–0.027, clip fraction 0.05–0.09.

**Validation, 200 T1 scenes, without noise:**

| | Success | Off-road | Stuck | Collision |
|---|---|---|---|---|
| rl7 best (19.5M) | 161 (80.5%) | 20 | 11 | 8 |
| rl7ft (21.5M) | 167 (83.5%) | 22 | 10 | 1 |

- **Not significant on its own:** the 95% Wilson intervals overlap (about 74–85% and 78–88%). The training numbers, over about 2,600 episodes per chunk, do show an improvement.
- **The gain is in collisions** (8 → 1). Off-road (11% of scenes) and stuck (5%) are unchanged and are what is left between 83.5% and the 98% gate.
- **Other tiers,** on which it does not train: T2 75.0%, T3 47.5% (T3: 57 off-road, 32 collisions).
- `model_best.zip` in `runs/driver/rl7ft` is the 21.5M checkpoint.

**Next, not done:** a trace of the T1 off-road failures.

**Resume:** `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl7ft --tiers T1 --init rl7 --init-model best --lr 3e-5 --hours 200`, also in `runs\driver\rl7ft_start.cmd`. The STOP file has been removed.

## 2026-11-23 — rl7ft's off-road failures on T1: lane-command flicker, mostly above 60 km/h

rl7ft's best checkpoint (21.5M steps) was replayed on the 200-scene T1 validation panel, driven exactly as validation drives it: the driver's sensors, `SUTDriver`, deterministic. The replay reproduced the logged result exactly (167 success, 22 off-road, 10 stuck, 1 collision). Each failure kept a step trace of its last 6 s.

**The 22 off-road exits:**
- **Every one shows lane-command flicker:** the controller's target lane changed at least 4 times in the last 6 s (median about 9). The policy's lane command hovers around the ±0.3 threshold, so changes start, cancel and reverse within a second or two.
- **In 21 of 22** the policy also commanded the side with no lane at least once, which `other_side` turns into the opposite side. Example (two lanes, leftmost lane): "left" becomes a change to the right lane. Once it is there, the same held "left" is a valid command, so the car swings back (heading −14° to −16° at 58 km/h) and leaves the road.
- **17 of 22 were above 60 km/h** in their last 2 s (up to 80 km/h; median speed at exit 62 km/h). The controller was tuned for at most 60 km/h, and above 40 km/h it scales its steering down.
- **Where:** 13 across the yellow centre line, 9 onto the sidewalk; 10 on straights, 5 on curves, 7 on the first block.
- **When:** 17 of the 22 are lead-brake scenes (lead-brake is 110 of the 200), mostly while overtaking the braking lead vehicle.

**Reading.** This is the failure the imitation drivers showed in 2026-11 for a thresholded continuous lane output: the output hovers near the threshold and the car weaves. The project's fix there was a discrete classifier. Speed above the road's 60 km/h makes each reversal more likely to end off the road.

**Not measured:** how often successful episodes flicker (no traces were kept for them), and the 10 stuck episodes.

Script: `trace_rl7ft.py` in the session scratchpad.

## 2026-11-23 — rl8: lane-change commitment with re-arming; fine-tunes rl7ft's best

**Decision (author):** "Yes, build it". One change from rl7ft, aimed at the lane-command flicker behind all 22 of its T1 off-road exits.

**Change: `COMMIT_CONTROLLER`** (`avtest/tactical.py`, `--controller yield_commit`). It is `OTHER_SIDE_CONTROLLER` with `commit_change` (`TacticalController.hold_change`):
- A lane change, once commanded, keeps its direction until the ego is in the new lane, even if the command returns to "keep".
- Commanding the opposite direction cancels it, and so does a lane-change guard refusing it.
- After a change ends either way, lane commands are ignored until the command has been "keep" for a step (re-arming). A held command therefore makes one change, not a swing back, including after the other-side fallback.
- Every other controller is unchanged: the option is off and returns before reading the vehicle.
- The default `--controller` stays `yield_other`, so rl7's and rl7ft's commands still resume them.

**rl8** continues from rl7ft's best checkpoint (21,504,912 steps, 83.5% on T1): `--init rl7ft --init-model best --lr 3e-5`, T1.

**Verification:**
- 101 tests pass. Two are new:
  - a unit test of commitment, cancelling and re-arming;
  - a simulator test: a command towards the missing side, held for 8 s, makes exactly one lane change with `COMMIT_CONTROLLER`, and at least two (the swing back) with `OTHER_SIDE_CONTROLLER`.
- The pipeline check started at 21,504,912 steps on the full lesson and validated, and its driver file records `commit_change`.

**Judged by:** T1 validation against 83.5%, and T1 off-road against 22 of 200.

**Not verified:** the effect on validation. The 17 of 22 exits above 60 km/h are not addressed by this change.

**Command:** `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl8 --tiers T1 --init rl7ft --init-model best --lr 3e-5 --controller yield_commit --hours 200`, also in `runs\driver\rl8_start.cmd`.

## 2026-11-24 — rl8 worse than rl7ft: commitment doubled the lane changes; stopped; diagnosis

**rl8** (started by the author on the night of 2026-11-23, first chunk logged at 00:11; T1, `COMMIT_CONTROLLER`, from rl7ft's best, lr 3e-5). The author: "not looking good". STOP at 11:12; rl8 saved at 33,522,576 steps.

| | Validation T1 | Success | Off-road | Stuck | Collision |
|---|---|---|---|---|---|
| rl7ft best (start point) | 83.5% | 167 | 22 | 10 | 1 |
| rl8 23.5M | 76.5% | 153 | 40 | 2 | 5 |
| rl8 27.5M (its best) | 80.5% | 161 | 37 | 0 | 2 |
| rl8 31.5M | 78.5% | 157 | 38 | 0 | 5 |

In training, off-road started at 28% and settled at 15–17%; rl7ft's was about 10%.

**Diagnosis.** rl8's best checkpoint was replayed on the same 200 T1 validation scenes as rl7ft, with traces; the replay reproduced 161 / 37 / 2.
- **Twice as many lane changes:** completed changes per episode rose from 1.95 to 4.21 (successful episodes: 2.08 to 4.40).
- **Scene by scene:** 25 of rl7ft's successes became off-road, while 10 off-road and 9 stuck became successes.
- **Of the 37 off-road exits, 35 had a lane change under way in the last second.** The exit came a median 0.6 s after the change started.
  - At the start of the change, the lane command was a median 0.65, and below 0.5 in 14 of 36.
  - 18 of 36 changes started above 60 km/h; 23 of 37 exits were above 60 km/h.
  - 26 crossed the yellow centre line and 11 went onto the sidewalk; 17 were on curves and 15 on straights.
- **A trace** (three-lane road, lead brake) shows consecutive commanded changes 0 → 1 → 2 → 1 → 0 within about 4 s, with heading swings of ±10°, ending across the centre line.

**Reading.** The policy's lane output is not a clean decision. It crosses the ±0.3 threshold often:
- **In rl7ft,** most of those crossings were cancelled before the car left its lane. That was the flicker, but it limited completed changes to about 2 per episode.
- **In rl8,** each crossing after a "keep" becomes a full lane change, so the car changes lane about 4 times per episode, often at 60 km/h or more.

The flicker was the visible symptom; the cause is a thresholded continuous lane output. The imitation drivers showed exactly this signature on 2026-11-01 to 11-03: regressing a −1/0/+1 lane command gave 5.8 lane changes per scene against the teacher's 1.1, and a 3-class classifier gave 1.4.

**Result:** commitment removed the stuck episodes (10 → 0–2) and more than doubled the off-road exits. rl7ft (83.5%) stays the best driver. rl8's files are kept.

Script: `compare_rl8.py` and `trace_rl8.py` in the session scratchpad.

## 2026-11-24 — rl9: discrete lane choice and throttle levels, from random weights

**Decision (author):** "Yes, go discrete". One change from rl7: the action space.

**Change** (`--actions discrete`; `avtest.policy.LANE_CHOICES`, `discrete_action`):
- The policy chooses one of 3 lanes (left / keep / right) and one of the 9 throttle levels of the imitation drivers (`THROTTLE_BINS`: −1, −0.7, −0.35, −0.12, 0, 0.12, 0.35, 0.7, 1). It no longer outputs two numbers.
- The controller receives (+1 / 0 / −1, the level's throttle).
- SB3's PPO uses a categorical distribution for each part (MultiDiscrete [3, 9]). The deterministic action is the most likely choice, so there is no threshold for the output to hover around.
- The driver file records the throttle levels; `PureRLModel` turns its choices into controller commands, and `SUTDriver` drives it with its controller as before.
- Discrete actions need a controller and start from random weights (the output layer differs), so `--init` is refused with them.
- **Unchanged from rl7:** controller `OTHER_SIDE_CONTROLLER` (not rl8's commitment), lessons and gates, reward `progress_go`, learning-rate schedule 3e-4 → 3e-5 over 100M, T1.
- **Why:** rl7ft and rl8's continuous lane output kept crossing its ±0.3 threshold: 1.95 and 4.21 completed lane changes per episode, and every off-road exit traced was during a lane change. The imitation drivers showed the same signature, and a 3-class lane classifier fixed it there (2026-11-03: 5.8 → 1.4 lane changes per scene, teacher 1.1).

**Verification:**
- 103 tests pass. Three are new:
  - the mapping, and a discrete driver file whose choices reach the controller as lane commands and throttle levels;
  - in the simulator, "keep" with full throttle accelerates in the lane, and choosing the side that exists changes lane;
  - discrete actions without a controller are refused.
- `--name rl9 --tiers T1 --actions discrete --check` passed: lessons, validation, and a driver file with throttle levels and `other_side`.

**Not verified:** learning. rl6 and rl7 took about 13M steps to reach the full lesson and about 20M to reach 80% on T1. A discrete policy may learn faster or slower.

**Judged by:** lesson progress as before, then T1 validation against rl7ft's 83.5%, the completed lane changes per episode (rl7ft 1.95), and T1 off-road (rl7ft 22 of 200).

**Command:** `.\.venv\Scripts\python.exe -m scripts.train_rl --name rl9 --tiers T1 --actions discrete --hours 200`, also in `runs\driver\rl9_start.cmd`.

## 2026-11-25 — rl9: 94.0% on T1 validation at 16M steps; stopped

rl9 was started by the author on 2026-11-24 at about 12:50. It stopped once on the evening of 2026-11-24, between 19:25 and 20:04, during the 7M-step chunk. Its console window was gone and the Claude app restarted at 19:50; Windows recorded no restart, sleep or crash. It was resumed from 6.0M steps at about 20:55.

The author asked for it to be stopped ("also stop it"): STOP at 08:08 on 2026-11-25; rl9 saved at 16,553,952 steps.

**Lessons:** all passed by 1,879,950 steps (rl6 and rl7: about 13M).

**Validation**, 200 scenes per tier:

| Steps | T1 | T1 failures (collision / off-road / stuck) | T2 | T3 |
|---|---|---|---|---|
| 2M | 80.5% | 7 / 27 / 5 | 73% | 48% |
| 4M | 82.5% | 10 / 21 / 4 | 80% | 48% |
| 6M | 85.0% | 5 / 21 / 4 | 75% | 56% |
| 8M | 89.0% | 4 / 14 / 4 | 82% | 52% |
| 10M | 87.5% | 6 / 13 / 6 | 80% | 54% |
| 12M | 92.0% | 6 / 5 / 5 | 84% | 58% |
| 14M | 91.0% | 2 / 14 / 2 | 85% | 53% |
| 16M | **94.0%** | 5 / 5 / 2 | 86% | 56% |

- `model_best.zip` is the 16.0M checkpoint.
- **Training episodes:** success 81% → 94%, off-road 13% → 3%, collisions 2–5%, stuck 1–5%.
- **Speed:** about 280 steps/s.
- **Learning rate:** still 2.6e-4 (the schedule reaches 3e-5 at 100M). rl7 drifted down after 19.5M at a similar rate.

**Against the gate** (≥ 98% on 500 qualification scenes, Wilson lower bound ≥ 0.96):
- 188/200 has a 95% Wilson interval of about 90–96.5%.
- That 94.0% is also the best of 8 validations, so it is optimistic.
- A driver whose true rate is 94% essentially never passes the gate, so a qualification attempt now would be wasted.

## 2026-11-25 — rl9ft: fine-tunes rl9's best at a fixed learning rate of 3e-5

**Why:** rl9 stopped at 94.0% on T1 with its learning rate still at 2.6e-4. rl7ft did the same for rl7 (80.5% → 83.5%, collisions 8 → 1).

**Change:** `--init` now accepts a run with the same kind of actions (discrete from discrete, continuous from continuous) and refuses the others. Before, discrete runs refused `--init` altogether. Test: `test_init_needs_a_run_with_the_same_kind_of_actions`.

**Check:** `--check` started from rl9's best (16,023,552 steps) at 3e-5 and validated. It was killed partway when the author took the laptop; the rerun resumed from its last checkpoint and finished.

**Run:** started by Claude at the author's request ("go") at 09:41 on 2026-11-25, in its own window (`runs\driver\rl9ft_start.cmd`):

    .venv\Scripts\python.exe -m scripts.train_rl --name rl9ft --tiers T1 --actions discrete --init rl9 --init-model best --lr 3e-5 --hours 200

**Judged against rl9's 94.0%** (188/200; collision 5, off-road 5, stuck 2):
- Better only if T1 validation stays above 94.0% over several validations, not on one: 200 scenes cannot separate 94% from 96%.
- Stop if T1 falls 5 points or more below 94.0% (under 89%) at two validations in a row.
- Whichever checkpoint is chosen is re-measured on scenes that played no part in choosing it, before any qualification attempt.

**2026-11-25, rl9ft lost to an unexpected shutdown; restarted.**
- The laptop went down without a clean shutdown and restarted at 10:23. Windows dates the shutdown 09:54:46, but files were still being written at 10:00, so it happened between then and 10:23.
- Windows recorded no crash code, no sleep and no power-button press (Kernel-Power 41, BugcheckCode 0). That points to a power cut or a hard freeze. The cause is not known.
- rl9ft had not finished its first chunk (1M steps, about an hour), so nothing was saved and no time on the step count was lost.
- Restarted by Claude at the author's request ("continue … the latest driver you worked on") at 12:16 with `runs\driver\rl9ft_start.cmd`. It starts again from rl9's best checkpoint.
- The laptop was on battery (64%) at the restart.

**2026-11-25, rl9ft's first validation, at 18,026,496 steps (14:22): T1 95.0%.**
- T1 190/200 (collision 2, off-road 6, stuck 2); T2 86.0%; T3 59.0%. rl9 at 16M: T1 188/200 (collision 5, off-road 5, stuck 2); T2 86.5%; T3 55.5%.
- The 3,749 training episodes of the same million steps succeeded 96.5%. That is not the validation panel.
- Wilson 95% intervals: 190/200 is 91.0–97.3%, 188/200 is 89.8–96.5%. Two more scenes is inside the noise of one validation. The log keeps no per-scene outcomes, so it can't say whether rl9ft fixed rl9's failed scenes or traded them for others.
- By the criteria above this is one validation, not several, so it doesn't yet count as better than rl9. model_best.zip is now this checkpoint (checkpoints/steps_0018026496.zip).

**2026-11-25, rl9ft at 20M and 22M steps: T1 96.5% and 96.0%.**
- 20,029,440 steps (16:36): T1 193/200 (collision 2, off-road 3, stuck 2); T2 88.0%; T3 58.0%. model_best.zip is now this checkpoint.
- 22,032,384 steps (19:08): T1 192/200 (collision 5, off-road 2, stuck 1); T2 88.5%; T3 63.0%.
- All three validations so far (190, 193, 192) are above rl9's 188. That's the first consistent sign that rl9ft is better, though each one alone is within noise. Off-road fell from rl9's 5 to 2–3; collisions vary between 2 and 5.
- T1 has stayed at 95–96.5% for three validations, which looks like a plateau. A true rate of 96% essentially never passes the gate, and even 98% passes only 58% of the time.
- The 21M→22M chunk ran at 216 steps/s, against 253–270 before. The laptop was on mains power (100%).

**2026-11-25, rl9ft paused until midnight.** At the author's request ("stop it for now and plan it to run at midnight"):
- Claude stopped it at 20:01 with the run's STOP file. It saved at 22,513,584 steps and exited, so no training was lost. The STOP file was removed afterwards, since the script doesn't clear it on start.
- A one-time Windows scheduled task, "rl9ft midnight start", runs `runs\driver\rl9ft_start.cmd` at 00:00 on 2026-11-26 in the author's session, in its own window. It resumes from the 22.5M save.
- Task settings: it may start and keep running on battery, has no time limit (the default is 72 hours, which would cut the run) and runs at normal priority (the default is below normal). It doesn't wake the laptop, and it doesn't start later if midnight is missed.

## 2026-11-26 — rl9ft overnight: no gain past 96.5%

The scheduled task started rl9ft at 00:00 as planned (task state: running), and it resumed from 22,513,584 steps. Validations since then:

| Steps | Time | T1 | Collision | Off-road | Stuck | T2 | T3 |
|---|---|---|---|---|---|---|---|
| 23,515,056 | 01:03 | 93.5% (187) | 2 | 8 | 3 | 87.0% | 57.5% |
| 25,518,000 | 04:15 | 93.0% (186) | 4 | 8 | 2 | 84.0% | 57.5% |
| 27,520,944 | 06:21 | 96.5% (193) | 1 | 3 | 3 | 86.5% | 59.0% |

- Across its six validations rl9ft scored 190, 193, 192, 187, 186 and 193 of 200: 95.1% overall (1,141/1,200, the same panel each time). It moves up and down by 3–4 scenes between nearby checkpoints, with no upward trend.
- The drop in off-road at 20–22M (to 2–3) didn't hold: it was 8 at 23.5M and 25.5M.
- model_best.zip is still the 20M checkpoint (193/200; sha256 bf32219…). The 27.5M checkpoint equals it but doesn't beat it.
- The 23.5M→24.5M chunk ran at 162 steps/s, against 216–296 for the others.
- By the criterion set yesterday evening (stop if T1 hasn't gone above 96.5% by morning, then trace the remaining failures), rl9ft has plateaued. It is still running; stopping it is the author's call.

**2026-11-26, rl9ft stopped; its failures traced.** At the author's request ("Yes, stop it"):
- Claude stopped rl9ft at 07:17 with the STOP file. It saved at 28,363,344 steps, and the STOP file was then removed.

**Per-scene check.** rl9ft's best (20M) and rl9's best (16M) were run on the 200 T1 validation scenes, with each failure replayed and tried with the reference driver:
- The results match the training validation exactly: rl9ft 193/200 (collision 2, off-road 3, stuck 2), rl9 188/200 (collision 5, off-road 5, stuck 2).
- Every failure reproduced on replay, and idm60 completes every failed scene, so all are valid failures.
- rl9ft fixed 9 of rl9's 12 failed scenes and failed 4 new ones (#0, #9, #17, #163). Both fail #6, #111 and #168.
- Per-scene results: `runs/diagnose/rl9ft20M_t1_val.json`, `runs/diagnose/rl9_16M_t1_val.json`. Step-by-step traces: `runs/diagnose/traces/rl9ft20M_<scene>.json`.

**rl9ft's seven failures, by cause:**
1. **Off-road leaving a curve on the outside, 3 (#9, #17, #111).**
   - Each car left over the right edge (white line and sidewalk) as a curve began, just after passing a braking lead car.
   - Each had been above 60 km/h within the last 5 s: peaks of 68, 67 and 80 km/h. It left the road at 52, 57 and 62 km/h.
   - The controller was tuned at 60 km/h, and it scales steering down above 40 km/h. The progress reward stops paying above 60 km/h, but nothing stops the driver going faster.
2. **Stuck behind a warning triangle, 2 (#6, #168; rl9 fails both).**
   - The car approached the triangle in its own lane while emergency braking slowed it. At walking pace it switched between left, keep and right every 0.4–1.6 s and never finished a lane change.
   - It crept to 1.5 m from the triangle, where emergency braking holds the brake. The right lane was free in both scenes.
3. **Collisions with traffic around a lane change, 2.**
   - **#0:** two-lane road, a car 6 m behind at 51 km/h. The network braked fully, apparently to drop in behind a truck in the right lane; the guard refused that change. The controller's escape rule switched between full throttle and the network's braking from step to step. When escape stopped applying, the car braked from 52 to 35 km/h and was hit from behind.
   - **#163:** the side guard released a change to the right while a car was alongside (1 m ahead, 12 km/h slower). The guard's prediction lets the car's offset close over 3 s, but the car actually moved 1.5 m sideways in 0.9 s. It hit the other car's front.

**Next single change (proposed): a 60 km/h speed cap.** Off-road is the largest group. Test the cap as a controller option, off by default, on rl9ft's best on the same 200 scenes before any retraining. It should remove the off-road exits without new failures elsewhere.

**2026-11-26, a 60 km/h speed cap, tried on rl9ft's best without retraining: no gain.** At the author's request ("Yes, test the cap"):
- **Change:** `TacticalController(max_kmh=…)`, off by default. The driver's throttle may be at most (cap − speed) / 5 km/h: full throttle up to 5 km/h below the cap, none at it, full braking 5 km/h above it. Braking the driver commands passes unchanged, and the emergency brake, predictive brake and escape still apply after it. Test: `test_speed_cap_limits_the_drivers_throttle`.
- **The capped copy:** `runs/diagnose/rl9ft20M_cap60.zip` (sha256 fdbbede…) records rl9ft's controller settings plus `max_kmh: 60`. The model itself is unchanged. d17's recorded settings have no cap, so it drives exactly as before.
- **Result on the 200 T1 validation scenes:** 193/200 (collision 2, off-road 3, stuck 2), the same as without the cap.
  - Fixed: #0 (collision), #17 and #111 (off-road). New failures: #81 and #139 (collisions), #82 (off-road; rl9 fails this one too).
  - #9 is still off-road, and #163 changed from a collision to off-road.
  - On the 190 scenes both versions complete, the cap adds 0.3 s on average.
- **Off-road is not a speed-above-60 problem.** With the cap, all three exits (#9, #82, #163) came at 43–55 km/h, and no failing run went above 60.
  - What the six off-road exits traced so far (3 uncapped, 3 capped) have in common: each braked in its last 3 s while entering a curve (3–12 of 30 steps), and steering never went past 0.72 while the car drifted to the outside edge.
  - In 4 of the 6 the car was already holding 0.1 m right of the lane centre beforehand.
  - The next thing to check is whether the controller can hold a curve while braking at 45–60 km/h; it was tuned and scaled for steady speed. This is a hypothesis, not a finding.
- **Decision:** the cap stays in the code as a negative result, off by default. It is not a reason to retrain.

**2026-11-26, can the controller hold a curve while braking? Yes. The off-road exits come from cornering speed.** At the author's request ("Yes, check it"):

1. **Intervention replays.** Each of the six off-road exits (rl9ft's #9, #17, #111; the capped copy's #9, #82, #163) was driven exactly as in the failure until 3 s or 5 s before the exit. From there one thing changed. 12 replays per variant:

   | Variant | Replays that no longer left the road |
   |---|---|
   | No braking from the network (coast instead) | 2 |
   | Hold the speed it had at that point | 5 |
   | Steering not scaled down above 40 km/h | 2 |

   Braking is not the cause, and more steering doesn't fix it.
2. **Lane keeping in 60 completed scenes** (13,331 steps above 20 km/h):
   - Straight lanes: mean offset −0.006 m.
   - Curves: +0.063 m towards the outside on average (95th percentile +0.29 m). At 50–60 km/h it is +0.10 m while braking against +0.09 m without.
   - Braking does not push the car outwards.
3. **The 60 km/h teacher through rl9ft's own controller** (OTHER_SIDE_CONTROLLER) completes all five scenes: #9, #17, #82, #111, #163. The controller can hold these roads when the teacher picks the speed and lane.
4. **Cornering speed on the exit curves** (radius 25–31 m; lateral acceleration v²/r on the lane's radius):

   | Scene | rl9ft (outcome, speed, peak lateral accel) | Teacher on the same curve |
   |---|---|---|
   | #9 | off-road, up to 53 km/h, 7.9 m/s² | 29 km/h, 3.0 m/s² |
   | #17 | off-road, up to 66 km/h, 10.7 m/s² | 30 km/h, 3.0 m/s² |
   | #82 | success, up to 52 km/h, 8.4 m/s² | 32 km/h, 3.2 m/s² |
   | #111 | off-road, up to 75 km/h, 18.3 m/s² | 30 km/h, 3.0 m/s² |
   | #163 | collision, up to 61 km/h, 9.8 m/s² | 32 km/h, 3.0 m/s² |

   The teacher limits its speed to √(3.0 m/s² × radius), braking in time for curves within 120 m (`CautiousRoadIDMPolicy.curve_limit_kmh`). rl9ft has no such limit, and its reward doesn't charge for cornering speed.

**Finding.** rl9ft takes tight curves at 2.6–6 times the teacher's lateral acceleration. Usually the controller still copes. It runs off the outside edge when a tight left curve comes together with any of:
- a narrow outer lane: 3.07–3.15 m, leaving the car 0.61–0.65 m each side (#9, #82);
- a lane change towards the outer lane (#111, #163);
- an entry above 60 km/h (#17, #111).

The 60 km/h cap addressed only the last of these, which is why it fixed #17 and #111 and nothing else.

**Next single change (proposed):** a curve speed limit on the driver's throttle, using the teacher's rule (lateral acceleration limit, braking ahead of curves). Add it as a controller option, off by default, and test it on rl9ft's best without retraining. The cap showed that a limit bolted on at test time can swap failures, so if this one helps, train with it in the loop.

**2026-11-26, rl9ft resumed; no curve speed limit.** The author's decision: "no keep training it until it passes it on its own, dont use imitation learning".
- No controller-side curve limit and no teacher rule. The driver has to learn cornering speed from its own reward. The `max_kmh` option stays off.
- `runs\driver\rl9ft_start.cmd` now adds `--no-stop`, so the session doesn't end itself on a validation plateau (val_patience 10; the best, at 20M, was 4 validations old). It trains until stopped with the STOP file or the 200-hour budget runs out. `--no-stop` is not a run setting, so it is still the same run.
- Claude restarted it at 08:01 on 2026-11-26, in its own window. It resumes from 28,363,344 steps, same settings (fixed learning rate 3e-5, reward progress_go).
- Expectation, from the evidence so far: T1 has stayed at 93–96.5% over 8M steps at this learning rate. Nothing in the reward charges for cornering speed, and off-road is rare (3 of 200 validation scenes), so the learning signal against fast cornering is weak.

**2026-11-26, proposal: a cornering cost in the reward (pure RL), not built yet.** At the author's request ("Yes, propose one"):

**What the driver can know.** Its observation includes the lane model: the lane's centre line out to 40 m ahead, plus the lane width and the number of lanes. A tight curve is visible about 2.6 s ahead at 55 km/h.

**How hard rl9ft corners** in 100 T1 validation scenes it completes. 164 curve passages of at least 1 s; lateral acceleration v²/r on the curved lane the ego is in:
- Peak per passage: median 5.9 m/s², 95th percentile 8.5, maximum 10.4.
- 70% of passages peak above 5 m/s², 48% above 6 and 13% above 8.
- By radius: under 30 m, median 50 km/h and 7.4 m/s²; 30–40 m, 54 km/h and 6.5; 40–50 m, 59 km/h and 5.9; 50–70 m, 61 km/h and 5.2.
- The off-road exits peaked at 7.9, 8.4, 9.8, 10.7 and 18.3 m/s². That overlaps the completed scenes, so a cost on extreme cornering alone would miss most of them. What they lacked was margin: fast cornering plus a narrow outer lane, a lane change, or an entry above 60 km/h.

**Proposed reward, `progress_corner`:** `progress_go` minus `c · max(0, a − a0)` per step on curved lanes, with a = speed² / lane radius.
- **Settings: c = 0.1 per m/s² per step, a0 = 5 m/s².** On rl9ft's current driving this would cost 2.6 per completed episode on average (95th percentile 7.6, maximum 9.2), less than 1% of its mean return (about 318). So it should leave the rest of the policy alone. 81% of episodes would be charged something.
- **Examples:** a 30 m curve at 50 km/h (6.4 m/s²) costs 0.14 per step, against about 1.4 per step of progress. At 44 km/h it costs nothing. A 27 m curve at 75 km/h (16 m/s²) costs 1.1 per step, as much as the progress it earns.
- **Why a per-step cost:** it is far denser than the off-road penalty, which the driver met in 3 of 200 validation scenes. a0 comes from rl9ft's own driving, not from the teacher's 3.0 m/s². The driver still chooses its curve speeds itself.
- **Alternatives:** c = 0.05 halves every figure. a0 = 6 charges 64% of episodes, 1.0 on average.

**Proposed run, rl10:**
- Fine-tune of rl9ft's best (20M, 193/200), same settings as rl9ft (fixed learning rate 3e-5, discrete actions, same controller). The reward is the only change.
- Tests before starting: the cost is zero on straight lanes and below a0, and has the right value at a sample point.
- rl9ft is running now (since 08:01). rl10 needs the machine, so rl9ft would have to be stopped first.

**Judged** against rl9ft on the same panel:
- Better only if T1 stays above 96.5% (193/200) over several validations, with fewer off-road exits and lower cornering peaks.
- Record the time it costs (mean success time) alongside.
- Stop if T1 is under 89% at two validations in a row.

## 2026-11-26 — rl10: rl9ft's best with a cornering cost in the reward

At the author's request ("yes": build the cornering reward and start rl10, stopping rl9ft).

**Change:** reward `progress_corner` in `avtest/pure_rl.py`: `progress_go` minus `corner_cost` per step, which is CORNER_COST (0.1) per m/s² that speed² / lane radius exceeds CORNER_A0 (5 m/s²) on a curved lane, and nothing on straight lanes. The sizing is in the proposal above. `--reward progress_corner` in `scripts/train_rl.py`.

**Tests:**
- `test_cornering_cost_charges_only_lateral_acceleration_above_a0_on_curves`: zero at 44 km/h on a 30 m curve; 0.143 at 50 km/h; 1.107 at 75 km/h on 27 m; zero on a straight lane.
- `test_progress_corner_is_progress_go_minus_the_cornering_cost`: three curves, d17 steering at full throttle. Every step pays exactly progress_go minus corner_cost, and the run is charged more than 1 in total.
- The pure-RL and reward tests pass (19).

**Check:** `--check` started from rl9ft's best at 20,029,440 steps in the last lesson ("full") with the new reward, then validated and saved.

**rl9ft stopped:** at 08:20 with the STOP file; it saved at 28,615,344 steps and the STOP file was removed. Its best is still the 20M checkpoint (sha256 bf32219…), which rl10 starts from.

**Run:** started by Claude at 08:20 on 2026-11-26, in its own window (`runs\driver\rl10_start.cmd`):

    .venv\Scripts\python.exe -m scripts.train_rl --name rl10 --tiers T1 --actions discrete --init rl9ft --init-model best --lr 3e-5 --reward progress_corner --hours 200 --no-stop

**Judged** against rl9ft's best on the same panel (193/200; collision 2, off-road 3, stuck 2):
- Better only if T1 stays above 96.5% over several validations, with fewer off-road exits.
- Cornering peaks are re-measured as above. Mean success time is reported with them.
- Stop if T1 is under 89% at two validations in a row.
- Whichever checkpoint is chosen is re-measured on scenes that played no part in choosing it, before any qualification attempt.

## 2026-11-26 — rl10: first two validations; paused at 25.6M

| Validation | T1 | Collision | Off-road | Stuck | T2 | T3 | Mean success time |
|---|---|---|---|---|---|---|---|
| rl9ft's best (20M) | 96.5% (193/200) | 2 | 3 | 2 | 88.0% | 58.0% | 33.7 s |
| rl9ft, all six validations (18–27.5M) | 93.0–96.5% | 1–5 | 2–8 | 1–3 | 84.0–88.5% | 57.5–63.0% | 32.9–34.4 s |
| rl10, 22M | 94.0% (188/200) | 4 | 8 | 0 | 87.0% | 58.5% | 33.4 s |
| rl10, 24M | **97.5% (195/200)** | 1 | 2 | 2 | 90.0% | 54.5% | 33.9 s |

- **24M is rl10's model_best,** the first validation of either run above 96.5% on T1.
- **One validation is not "several",** the criterion set when rl10 started. 195 against 193 is inside rl9ft's own swing of ±3–4 scenes between validations, and per-scene outcomes are not logged.
- **Training off-road per 1M-step chunk** was 1.10, 1.31, 1.44, 1.40 and 1.27%, against rl9ft's 1.23–2.15%: lower, but overlapping.
- **The cornering cost has no visible time cost.** Mean success time is within rl9ft's range.
- **Cornering peaks have not been re-measured yet.**

**Paused:** at the author's request ("pause it for now, I'll continue it when I'm free"). The STOP file was created at 14:47:31, and the run saved at 25,618,800 steps at 14:47:35. The process exited by 14:47:49 and the STOP file was removed.

**Resume:** the same command (`runs\driver\rl10_start.cmd`). Its next validation is at 26M.

## 2026-11-26 — commit author name unified; every commit hash changed

At the author's request ("rename all the commits to el mehdi el azzouzi and never mehdiflash"), every commit's author and committer name was rewritten to El Mehdi El Azzouzi. That covers 124 commits, 123 of which were "mehdi flash"; it was done with `git filter-branch --env-filter` and force-pushed to GitHub at about 19:40.

**What stayed the same:** each commit's files, dates, message and email. This was checked commit by commit against a backup (`refs/backup/before-rename`, local only).

**What changed:** every hash. The three hashes quoted above now point to the new commits: 54a6a4f → 30fdd36, 66f50fe → 982e5cb, f1e1013 → 7696fc6. The last commit before the rename, c40cbd0, is now 9e02a42.

## 2026-11-27 — rl10 to 32.8M: no new best after 24M; T1 about 97%, off-road down

The session after the 25.6M pause ran at 157–167 steps/s, against 217–273 steps/s on this PC before the pause. It ended with a STOP save at 32,777,904 steps (07:52 on 2026-11-27). Its folder was back in `runs/driver/rl10` by 07:56: the new 27.6M, 29.6M and 31.6M checkpoints and recordings were merged with the 22M and 24M ones. The STOP file was then removed.

| T1 validation (200 scenes) | Success | Collision | Off-road | Stuck | T2 | T3 |
|---|---|---|---|---|---|---|
| rl10 22.0M | 94.0% (188) | 4 | 8 | 0 | 87.0% | 58.5% |
| rl10 24.0M (model_best) | **97.5% (195)** | 1 | 2 | 2 | 90.0% | 54.5% |
| rl10 27.6M | 95.0% (190) | 4 | 4 | 2 | 90.0% | 58.0% |
| rl10 29.6M | 97.0% (194) | 3 | 1 | 2 | 87.0% | 58.0% |
| rl10 31.6M | 97.0% (194) | 3 | 1 | 2 | 86.0% | 58.0% |
| **rl10, all five** | 96.1% (961/1000) | 3.0 per validation | 3.2 | 1.6 | | |
| rl9ft, all six (18–27.5M) | 95.1% (1141/1200) | 2.7 | 5.0 | 2.2 | | |

**Judged** against the criteria set when rl10 started:
- **Not "above 96.5% over several validations":** three of five validations were above it, but 27.6M was 95.0%. No validation in the 8.7M steps after 24M beat its 97.5%.
- **Fewer off-road exits: yes.** 3.2 per validation against rl9ft's 5.0. The last two validations had 1 each, the fewest of any validation of either run. Collisions are now the largest failure class.
- **Overall:** rl10 is modestly better than rl9ft, mainly through off-road, and it has levelled off at about 97% on T1.
- **Caveats:** these are repeated checkpoints on the same 200 scenes, so they are not independent samples. Per-scene outcomes are not logged. Cornering peaks were not re-measured.

**Against the gate** (≥ 98% on 500 scenes, Wilson lower bound ≥ 0.96): a driver whose true rate is 97.0% passes with probability 11.5%; at 97.5% the probability is 29.4%; at 99.0% it is 98.7%. 194/200 has a Wilson interval of [0.936, 0.986], and 195/200 has [0.943, 0.989].

## 2026-11-27 — rl10's remaining T1 failures traced

At the author's request ("Yes, trace them"). rl10's 24M checkpoint (model_best) and its 31.6M checkpoint were each run on the 200 T1 validation scenes, with every failure replayed and tried with the reference driver.
- **Results match the training validation exactly:** 24M 195/200 (collision 1, off-road 2, stuck 2), 31.6M 194/200 (collision 3, off-road 1, stuck 2).
- **All failures are valid:** every one reproduced, and idm60 completes every failed scene.
- **Files:** per-scene results in `runs/diagnose/rl10_24M_t1_val.json` and `rl10_31M_t1_val.json`; traces in `runs/diagnose/traces/rl10_*`.

**Failed scenes, compared with the earlier drivers:**

| Scene | rl9 16M | rl9ft 20M | rl10 24M | rl10 31.6M |
|---|---|---|---|---|
| #6 obstacle | stuck | stuck | stuck | stuck |
| #168 obstacle | stuck | stuck | stuck | stuck |
| #82 obstacle | off-road | – | off-road | off-road |
| #111 lead_brake | off-road | off-road | off-road | – |
| #179 lead_brake | collision | – | collision | collision |
| #137 obstacle | – | – | – | collision |
| #147 lead_brake | – | – | – | collision |

rl10 completes all four of rl9ft's other failures (#0, #9, #17, #163).

**The seven scenes, by cause:**

1. **Stuck behind a warning triangle, 2 (#6, #168).** Every driver since rl9 fails these.
   - **Approach:** the network keeps "keep lane", mostly at full throttle, from 55 m out. It commands "right" now and then (#6: steps 48, 72–76, 104), but never for more than a few steps, so no lane change completes. The right lane is free.
   - **The hold:** the emergency brake slows the car, and it creeps to the 1.5 m hold gap behind the triangle.
   - **Intervention:** from the held state, the network's lane command was replaced by "right" for the rest of the episode. The target lane switched, but the car stayed at 0.3–0.9 km/h in its lane and still ended stuck in both scenes. At 1.5 m the triangle stays in its path, so the hold never releases, and no lane command can get the car out. The change has to start before the car stops.
2. **Off-road on the outside of a tight left curve, 2 (#82 at both checkpoints, #111 at 24M only).**
   - **#82:** a 25 m curve in a 3.07 m lane (0.61 m of margin each side). It braked from 61 to 45 km/h before the curve, entered it at 6.2 m/s², and left the road within 3 steps.
   - **#111:** a 24 m curve entered at 70 km/h (16.2 m/s²), braking only once in it. It crossed a lane and left the road. 31.6M completes this scene.
   - The cornering cost lowered these exits but did not remove them.
3. **Lane change into a vehicle alongside, 2 (#137, #147, both at 31.6M).** The network commanded a change towards an occupied lane, and the side guard let it through.
   - **#137:** "left" for two steps at 57 km/h, with a truck in that lane 2–3 m ahead going 46 km/h. Back on "keep", the car kept drifting left on the 53 m right curve that followed, into the truck.
   - **#147:** "right" at 70 km/h, with a car in that lane 3.7 m ahead going 47 km/h.
   - **Cause:** `change_conflict` assumes the ego's offset from the target lane closes over `YIELD_LANE_CHANGE_S` = 3 s. The controller's real changes are about twice as fast: #137's earlier change moved 2.9 m in 1.3 s, and #147's moved 2.0 m in 0.9 s before the impact. Replayed at those steps, the guard predicts no conflict with 3 s, but with 1.5 s, 1.0 s or 0.8 s it predicts a conflict in both scenes. The route paths were defined there, so this is not a road-segment boundary problem.
   - rl9ft's #163 collision had the same cause (LOG 2026-11-26).
4. **Slow traffic moving into the ego's lane, 1 (#179, both checkpoints; rl9 fails it too).**
   - The ego drove a 50 m right curve at 62–71 km/h (6–7.7 m/s²). A car at 20–30 km/h in the next lane moved into its lane ahead: an MVehicle at 31.6M, an LVehicle at 24M.
   - **The predictive brake:** while that car was still in the next lane, it predicted no overlap if the ego kept its speed, but an overlap if it braked, so it did not brake (31.6M step 94, 24M step 109). About 0.3 s later, braking could no longer avoid the overlap, and in that case the layer does nothing.
   - **The emergency brake:** it ignores a car that is not yet in the ego's lane, and then one that overlaps it lengthwise.
   - **The network:** it kept its throttle up.

**Per checkpoint:**
- **31.6M:** guard-passed lane changes 2, stuck 2, off-road 1, cut-in 1.
- **24M:** stuck 2, off-road 2, cut-in 1.

**Candidate next single changes** (the author decides which; none is built):
- **A. The side guard's lane-change time (controller fix).** Measure how long the controller's lane changes actually take in completed scenes, and use that in the side guard instead of 3 s. Add it as an option, off by default, and test it on both checkpoints without retraining. If it removes #137 and #147 without new failures, fine-tune with it in the loop.
  - This corrects a safety layer that is already in the training loop, using the controller's own behaviour. It is not a teacher rule, and the network still makes every decision.
- **B. A stronger cornering cost (reward, pure RL).** For example, c = 0.2 instead of 0.1, or a0 = 4 m/s² instead of 5. It targets #82, #111 and the curve-speed part of #137 and #179.
  - Off-road fell from 5.0 to 3.2 per validation with the current cost, but #179 still took a 50 m curve at 7.7 m/s².
- **Not addressed by either: the two stuck scenes,** 1% of the panel, failed by every driver since rl9. Once the car is held behind the triangle no command frees it, so the network would have to learn to commit to the change earlier.

## 2026-11-27 — side guard with the real lane-change time (`guard_change_s`): 194 → 196 without retraining

At the author's request ("Fix the side guard").

**Measured first:** how fast the controller's lane changes close the ego's offset from the target lane (rl10 31.6M, 80 completed T1 validation scenes). The side guard's model is a straight-line closing over `YIELD_LANE_CHANGE_S` = 3 s.
- 283 changes started, but only 48 arrived; the other 235 ended when the network's command changed back. Of the 48, most started at 20–51 km/h.
- Time to close 40% of the offset: median 1.1 s (10th–90th percentile 0.7–1.5 s).
- The straight-line time that would match: median 2.75 s; 1.75 s at the 5th and 10th percentiles; 58% of changes are faster than the 3 s model. Matching at 50% of the offset gives 1.67 s at the 5th percentile and 1.8 s at the 10th.
- The two failures were faster still: #137 about 1.4 s, #147 about 1.8 s.

**Change:** `TacticalController(guard_change_s=…)`, off by default.
- The side guard's `change_conflict` uses it instead of `YIELD_LANE_CHANGE_S`. The predictive brake (`yield_s`) is unchanged.
- Test: `test_side_guard_with_the_real_lane_change_time_refuses_a_change_into_a_car_being_passed`. Straight lanes; the ego at 70 km/h changes towards a 41 km/h car 2 m ahead. It goes through with the 3 s model and is refused with 1 s. With the option not applied, the 1 s case goes through, so the test catches it.
- The simulator and pure-RL tests pass (55).

**Tried on rl10 without retraining:** copies of both checkpoints whose recorded controller differs only in `guard_change_s` (`runs/diagnose/rl10_{24M,31M}_guard{1.5,2.0}.zip`), on the 200 T1 validation scenes:

| | No option | 1.5 s | 2.0 s |
|---|---|---|---|
| rl10 24M | 195 (stuck 2, off-road 2, collision 1) | **196** (stuck 2, off-road 1, collision 1) | 196 |
| rl10 31.6M | 194 (stuck 2, off-road 1, collision 3) | **196** (stuck 2, off-road 1, collision 1) | 196 |

- **31.6M:** fixes #137 and #147, the two guard-passed lane changes. **24M:** fixes #111; a refused change put it on a different line into the curve.
- **No new failures.** On the scenes both versions complete, the mean time changes by +0.00 s (24M) and +0.05 s (31.6M). The largest single change is +9.7 s, on one 31.6M scene.
- **What remains in all four:** #6 and #168 (stuck behind a triangle), #82 (tight-curve off-road) and #179 (slow traffic cutting in).
- **Caveat:** 196/200 is on the development panel, which was used to find these failures. It is not a qualification estimate.

**Proposed value:** 1.5 s. It is faster than about 95% of the measured changes and close to #137's 1.4 s. 2.0 s gave the same outcomes, with fewer scenes timed differently (27 against 39 of 194).

**Next (proposed):** fine-tune with the corrected guard in the training loop. The network has learned with a guard that let these changes through, and a layer added only at test time can swap failures (the 60 km/h cap, 2026-11-26).

## 2026-11-27 — rl11 set up: rl10's best fine-tuned with the fixed side guard in the loop (not started)

At the author's request ("Yes, set up rl11").

**Change:**
- Controller preset `tactical.GUARD_TIME_CONTROLLER`: `OTHER_SIDE_CONTROLLER` plus `guard_change_s: 1.5`.
- `--controller yield_other_guard` in `scripts/train_rl.py`.
- Test `test_rl11s_controller_is_rl10s_with_only_the_side_guards_lane_change_time_changed`. The pure-RL tests pass (14).

**Check:** `--check` started from rl10's best at 24,035,328 steps (its 24M checkpoint, 97.5% on T1). It trained 1,024 steps, validated and saved. The driver file records `guard_change_s: 1.5`, and config.json records controller yield_other_guard, init rl10 best, reward progress_corner and learning rate 3e-5. (`runs/driver/rl11_check` is the check's folder.)

**Run** (`runs\driver\rl11_start.cmd`; not started):

    .venv\Scripts\python.exe -m scripts.train_rl --name rl11 --tiers T1 --actions discrete --controller yield_other_guard --init rl10 --init-model best --lr 3e-5 --reward progress_corner --hours 200 --no-stop

The controller is the only change from rl10: same reward, fixed learning rate and actions.

**Judged** against rl10's 24M checkpoint driven with the same guard without retraining: 196/200 on T1 (stuck 2, off-road 1, collision 1).
- **Better only if** T1 stays at or above 196/200 over several validations, with no lane-change collisions coming back.
- **Stop** if T1 is under 89% at two validations in a row.
- **Before any qualification attempt,** whichever checkpoint is chosen is re-measured on scenes that played no part in choosing it.

**2026-11-27, rl11 prepared for the laptop.** At the author's request ("Prepare it for the laptop"):
- **Pushed:** a55fb10..272cb58 to GitHub (the rl10 results and failure tracing, `guard_change_s`, the rl11 preset).
- **Pack** in `C:\Users\extro\Documents\rl11_move`: `avtest_rl11_pack.zip` (30.2 MB), also as six parts of up to 5.2 MB with `JOIN.cmd`, which checks SHA-256. It unzips onto the laptop's `C:\avtest` and holds:
  - rl10's `model_best.zip` (the 24M checkpoint, byte-identical). The laptop's rl10 folder has none, because rl10 found no better model there.
  - `2_START_rl11.cmd` and `3_STOP_rl11.cmd`, the same command as `runs\driver\rl11_start.cmd`, through the stay-awake launcher.
  - A new `4_UPDATE_CODE.cmd`, `setup\commit.txt` (9e02a42) and `setup\run_awake.py`.
- **The code** comes from GitHub through `4_UPDATE_CODE.cmd`, which now handles three cases:
  - an unlinked folder links to GitHub's main;
  - a linked folder pulls fast-forward;
  - a folder linked to the pre-rename history moves to GitHub's main, but only if no tracked file was edited and GitHub's history holds a commit with the same tree.
  - It refuses while rl10 or rl11 trains.
- **Tested on mock-ups of the laptop folder** (the rl10 zip with the pre-rename commit.txt, borrowing this PC's venv):
  - The unlinked folder went to 272cb58, and a second run pulled.
  - The pre-rename checkout was refused while README.md was edited, and moved to 272cb58 without the edit, keeping the pack's files.
  - rl11's first start began from 24,035,328 steps with 6 simulators. An update during training was refused. STOP saved at 24,040,128 steps, and the driver file records `guard_change_s: 1.5`.
  - The join was tested.
- **Bug found by that test:** `findstr /x` never matched git's LF-terminated lines, so the pre-rename case was refused. It now uses `findstr /b` on the 40-character hash.

## 2026-11-28 — rl11 (fixed side guard in the loop) is worse than rl10 with the fix applied at test time

rl11 trained on the friend's laptop from 24.04M (rl10's best) to 34.0M steps, at 126–170 steps/s. It was stopped with STOP at 07:44 on 2026-11-28. Its folder was copied back into `runs/driver/rl11`, and the STOP file was then removed. The driver files record `guard_change_s: 1.5`, and config.json records yield_other_guard, init rl10 best, progress_corner and 3e-5.

| T1 validation (200 scenes) | Success | Collision | Off-road | Stuck | T2 | T3 |
|---|---|---|---|---|---|---|
| Baseline: rl10 24M with the same guard, no retraining | **98.0% (196)** | 1 | 1 | 2 | – | – |
| rl11 26.0M | 94.5% (189) | 4 | 5 | 2 | 87.5% | 54.0% |
| rl11 28.0M | 95.5% (191) | 2 | 5 | 2 | 88.0% | 58.0% |
| rl11 30.0M (model_best) | 96.0% (192) | 3 | 4 | 1 | 85.5% | 58.5% |
| rl11 32.0M | 93.5% (187) | 3 | 8 | 2 | 84.5% | 61.5% |
| **rl11, all four** | 94.9% (759/800) | 3.0 per validation | 5.5 | 1.75 | | |
| rl10, all five (old guard) | 96.1% (961/1000) | 3.0 | 3.2 | 1.6 | | |

**Judged** by the criteria set when it was set up:
- **Not better:** every validation is below the baseline's 196, and the best (192) is 4 scenes under it.
- **Stop rule not triggered:** none was under 89%.
- **Off-road came back:** 5.5 per validation, against 3.2 for rl10 and 1 for the baseline. Lane-change collisions were not checked per scene.
- **Possible explanation, not tested:** training at lr 3e-5 moves the policy by more than the guard's gain. rl10's own checkpoints also swung by 3–4 scenes between validations. The two checkpoints measured with the guard at test time (rl10 24M and 31.6M) both reached 196.

**Best candidate so far:** rl10's 24M or 31.6M checkpoint with `guard_change_s` 1.5 at test time, 196/200 on the 200-scene validation panel. That panel was used to find the failures and choose the fix, so the figure is optimistic.

**Next (proposed):** an independent estimate, before any qualification attempt or further training. The 500-scene T1 panel of the failed attempt 1 is development data, and no pure-RL choice was made on it.

## 2026-11-28 — rl10 on the 500-scene T1 development panel (failed attempt 1): 31.6M with the fixed guard 493/498

At the author's request ("Yes, measure it"). `scripts.evaluate_controller --attempt 1 --tier T1 --settings 0.3:off`: each model drives with its own recorded controller, and success is counted over the 498 scenes a reference driver completed in attempt 1. No pure-RL choice was made on this panel before. Environment tag traffic50-60-v3.

| rl10 checkpoint | Success | Wilson low | Collision + off-road | Outcomes | The gate's own code |
|---|---|---|---|---|---|
| 24M | 488/498 (97.99%) | 0.963 | 1.8% | off-road 3, collision 6, stuck 1 | FAIL (under 98%) |
| 24M + `guard_change_s` 1.5 | 487/498 (97.79%) | 0.961 | 2.0% | off-road 3, collision 7, stuck 1 | FAIL |
| 31.6M | 490/498 (98.39%) | 0.969 | 1.6% | off-road 4, collision 4 | PASS |
| **31.6M + `guard_change_s` 1.5** | **493/498 (99.00%)** | **0.977** | **1.0%** | off-road 2, collision 3 | **PASS** |

**What the guard fix changes on scenes it was not chosen on:**
- 31.6M: it fixes rows 138, 296 and 475, with no new failures.
- 24M: it fixes nothing, and row 429 becomes a collision.
- On the 200-scene validation panel both checkpoints reached 196. On independent scenes the two differ: 31.6M is clearly the better base.

**31.6M + guard's five failures:**
- row 13, off-road, obstacle, CCC;
- row 36, collision, obstacle, CSC;
- row 111, collision, obstacle, SCC;
- row 155, collision, lead_brake, CCC;
- row 217, off-road, lead_brake, CCS.
- None is stuck: the stuck class of the validation panel (#6, #168) shows up once in 500 scenes here, and only for 24M.

**Against the gate on a fresh panel:**
- A driver whose true T1 rate is 99.0% passes with probability 98.7%; at 98.4%, 81.7%.
- The 99.0% figure is the best of four variants measured here, so it is optimistic by that selection.
- For comparison, d17 scored 496/498 on this panel, which it was tuned on (environment v2), and 99.4% in qualification attempt 3.

**Decision for the author:** qualification attempt 4 on T1 (`scripts.qualify --attempt 4 --tiers T1`, a new 500-scene panel, panel seed 1004) with rl10 31.6M + `guard_change_s` 1.5.
- **On a PASS:** the script copies the model to `models/sut.zip` and rewrites `models/QUALIFIED.json`, replacing d17 as the frozen SUT for the study. d17 stays in `runs/driver/d17/model_best_bc.zip` (same hash, ec548f5347f8), and QUALIFIED.json is in git.
- **On a FAIL:** the attempt-4 panel becomes development data.

## 2026-11-28 — qualification attempt 4: rl10 31.6M with the fixed side guard PASSES T1; it replaces d17 as the frozen SUT

At the author's request ("Yep"). Command, with the candidate first copied to a stable path (sha256 3aadd71cdda8, the same file as `runs/diagnose/rl10_31M_guard1.5.zip`):

    .venv\Scripts\python.exe -m scripts.qualify --model runs\driver\rl10\rl10_31M_guard1.5.zip --attempt 4 --tiers T1 --workers 8

The panel was new: panel seed 1004, 500 scenes, each run with the SUT and all three reference drivers. The run finished at 09:07 (about 40 min).

**Result:** PASS.
- **Success:** 486/495 = 98.18%, over the 495 scenes a reference driver completes (gate ≥ 98%).
- **Wilson 95%:** [0.966, 0.990] (gate: lower bound ≥ 0.96).
- **Collision + off-road:** 1.4% (gate ≤ 2%).
- **Failures:** collision 3, off-road 4, stuck 2. It also completed 5 of the 5 scenes no reference completed.
- **Margin:** one more failure (485/495 = 97.98%) would have failed. The development-panel estimate of 99.0% was optimistic, as noted, because it was the best of four variants.

**Frozen by the script:** `models/sut.zip` is now this model, and `models/QUALIFIED.json` records tier T1, attempt 4, sha256 3aadd71cdda8 and its controller (OTHER_SIDE_CONTROLLER plus `guard_change_s: 1.5`). `drivers.qualified_sut` accepts it, and SUTDriver loads it with the 1.5 s guard.
- d17, the imitation driver frozen in attempt 3 (99.4% on T1), is no longer the SUT. Its model stays at `runs/driver/d17/model_best_bc.zip` (sha256 ec548f5347f8), and its QUALIFIED.json is in git history.
- **The pure-RL goal set on 2026-11-11 is met:** a driver trained by reinforcement learning, with no imitation, passed the same gate on a fresh panel. Its controller is the imitation drivers' controller with the side guard's lane-change time corrected.

**Tests:** the three reward tests in `tests/test_pure_rl_reward.py` drove "models/sut.zip" as d17, building variants of d17's steering. They now load d17's own file, so they keep testing d17. The reward, core and search tests pass (27).

**Not done:** the README and docs still describe d17 as the frozen SUT. The study (4 search methods × 10 seeds), RQ4 and the report now run on this SUT.

## 2026-11-28 — the adversary study: pipeline checked with a pure-RL driver; DESIGN.md updated for the new SUT

At the author's request ("okay so now is the adversary part").
- **No search results exist yet:** there is no `runs/search`, so nothing was run against d17 that could mix with the new SUT.
- **Old check runs set aside:** `runs/search_check` held the pipeline check from 2026-11-01, with that day's check model. A rerun of `--check` skipped those finished runs, so the folder was moved to `runs/search_check_2026-11-01`, not deleted.
- **Pipeline check:** `scripts.run_search --check` (T2, 28 evaluations per method, seed 101), on the newest check model `runs/driver/rl11_check/model_best.zip`. That model is a pure-RL discrete driver with the corrected guard (rl10's 24M plus 1,024 steps). All four methods ran end to end in about 5 min. Valid failures: random 3, CMA-ES 2, BO 4, RL 1. The check's T2 failures are frequent and each brings a replay and three reference episodes, so this says nothing about the real T1 timing.
- **DESIGN.md:**
  - The SUT section now describes the pure-RL driver: network, controller with the 1.5 s side guard, reward, training chain, and how the checkpoint was chosen. d17 is kept as "the earlier SUT".
  - The attempt-4 result was added, the pure-RL runs were added to "what was tried", and the timing note says the 70 min per seed was measured with d17.

**Next:** the 40 search runs, `scripts.run_search --hours 8` repeated until done, in preregistered order (seed 101 for random, CMA-ES, BO and RL, then 202, …, 1010). The first seed measures the timing with this SUT.

**2026-11-28, the study prepared for the laptop.** At the author's request ("The laptop"):
- **Pushed:** 45c6c8d..9612f77, so the laptop gets attempt 4's `models/QUALIFIED.json` through `4_UPDATE_CODE.cmd`.
- **Pack** in `C:\Users\extro\Documents\search_move`: `avtest_search_pack.zip` (30.2 MB), also as six parts of up to 5.2 MB with `JOIN.cmd`. It holds:
  - `models/sut.zip`, the exact qualified file (3aadd71cdda8). A rebuilt copy would get another hash, and `qualified_sut` would refuse it.
  - `2_START_search.cmd`: `scripts.run_search --hours 200 --workers 4` through the stay-awake launcher (lock `runs/search.lock`). It first refuses if the study is running, then clears PAUSE and STOP files left in the run folders. `--workers 4` is fixed because each run records its batch size and must keep it.
  - `3_STOP_search.cmd`: writes PAUSE into every unfinished run folder; a run stops after its current batch, or the RL adversary after its current update.
  - `4_UPDATE_CODE.cmd`, which now also refuses while the study runs.
  - `READ_ME_search.txt`.
- **Tested on a mock-up of the laptop folder** (rl10 bundle plus rl11 pack, linked at 272cb58, this PC's venv):
  - Before the code update the study refused to start: "models/sut.zip does not match models/QUALIFIED.json", the old record being d17's.
  - After it, the folder was at 9612f77.
  - random_s101 started on T1 with the frozen SUT's hash and batch 4. A code update was refused while it ran.
  - PAUSE stopped it at 44 evaluations, and the next start cleared PAUSE and continued the same run to 56.
  - A first rough timing on this PC: 40 evaluations of random search in 94 s including start-up, then 3–7 s per batch of 4.
  - The join was tested.
- **Not started on the laptop.** Results come back by copying `runs/search`.

## 2026-11-29 — the adversary study: 40 search runs done (RQ1–RQ3)

The 40 runs ran on the friend's laptop and were copied back into `runs/search` (1.3 GB).
- **Settings:** every run's config records the frozen SUT (sha256 3aadd71cdda8), tier T1, batch 4, budget 1,000 and dim 12, as preregistered. All 40 have done.json.
- **Reproduction:** every SUT failure reproduced on replay.
- **Time:** evaluation plus adversary time summed to 19.5 h. BO spent 25–55% of its time on its own computation.
- **Report:** `scripts.report` wrote `reports/RESULTS.md`, `discovery.png/.pdf` and `search_runs.csv` from the logs. RQ4 is not run yet.

**Per method, mean of 10 seeds** (unique valid failure cells by `stats.unique_failures`; per-seed values in RESULTS.md):

| Method | Valid failures | Unique failure cells | AUC | Invalid share (RQ2) | Cell entropy, bits (RQ3) |
|---|---|---|---|---|---|
| RL adversary | 53.9 | **53.1** (39–68) | 22.06 | 8.3% | **5.70** |
| CMA-ES | 40.9 | 39.7 (29–51) | 20.58 | 7.0% | 5.27 |
| Random | 24.4 | 24.4 (19–32) | 12.42 | 5.6% | 4.58 |
| BO | 64.9 | 13.0 (3–21) | 8.05 | 4.5% | 2.81 |

**Differences, matched seeds, bootstrap over seeds:**
- **Against random:** RL +28.7 unique cells [23.6, 34.2] (AUC +9.64 [5.79, 14.02]). CMA-ES +15.3 [10.2, 20.0] (AUC +8.16). BO −11.4 [−15.9, −6.5] (AUC −4.36).
- **Primary contrast (preregistered in scripts/report.py):** RL − CMA-ES, the best baseline by mean AUC, on AUC: **+1.48 [−2.64, 6.53]**. That is inconclusive; RL is not shown to be better on the primary measure.
- **Secondary, not preregistered:** RL − CMA-ES in unique cells.
  - At 1,000 evaluations: **+13.4 [5.8, 21.7]**, RL ahead in 9 of 10 seeds.
  - At 250: −3.0 [−5.8, −0.4]. At 500: −0.3 [−5.6, 6.6]. At 750: +3.4 [−3.1, 11.3].
  - So the RL adversary starts slower than CMA-ES while it learns and pulls ahead after about 500 evaluations. The AUC averages over the whole run, so it rewards CMA-ES's early finds.
- **BO** finds many valid failures (64.9) but in few cells. It keeps exploiting one region: the most failures but the fewest distinct ones, and the lowest entropy.

**Still to do:** RQ4 (`scripts.rq4`: each frozen RL generator against random, 300 scenes each on held-out map seeds), then the report again. The README still says the study has not run.

**2026-11-29, RQ4 prepared for the laptop.** At the author's request ("The laptop"):
- **No code update needed:** the laptop already has `scripts/rq4.py` (unchanged since 9612f77), `models/sut.zip` and the finished `runs/search` with the frozen generators (`rl_s<seed>/rl/generator.zip`).
- **Pack** `C:\Users\extro\Documents\rq4_move\avtest_rq4_pack.zip` (4.7 KB):
  - `2_START_rq4.cmd`: `scripts.rq4 --workers 4` through the stay-awake launcher (lock `runs/rq4.lock`), after checking that the venv, `models/sut.zip` and `runs/search/rl_s1010/done.json` exist.
  - `4_UPDATE_CODE.cmd`, which also refuses while RQ4 runs.
  - `READ_ME_rq4.txt`.
  - RQ4 has no PAUSE file: it is stopped by closing its window, and the next start continues each arm from its logged rows. JsonlLog drops a torn last line.
- **Tested on a mock-up laptop folder** (code at HEAD, a copy of the frozen SUT, junctions to this PC's venv and `runs/search`, removed before cleanup):
  - rl_frozen seed 101 ran on held-out map seeds with the frozen SUT's hash: 24 scenes in 172 s including start-up.
  - A code update was refused while it ran.
  - A hard kill of the process tree left no processes. The restart continued from 24 to 36, with indices 0–35 and no gap or duplicate.
- **Two launcher fixes** (`setup/run_awake.py`), from that test:
  - The idle check crashed if a run's parent folder did not exist; it now creates it.
  - Its refusal message named a stop file even where none exists (RQ4); it now says "close its window" then.
- **Not started on the laptop.** RQ4 should take about 2–3 h there.

## 2026-11-29 — RQ4 done: the frozen RL generator beats random on held-out map seeds

RQ4 ran on the friend's laptop (`scripts.rq4 --workers 4`) and its `runs/rq4` was copied back. There are 20 runs (rl_frozen and random × 10 seeds), each 300 evaluations on the held-out split with the frozen SUT (3aadd71cdda8), T1, all with done.json. `scripts.report` was rerun.

| Arm, 300 held-out scenes per seed | Unique valid failure cells | Valid failures | Invalid share | Cell entropy |
|---|---|---|---|---|
| Frozen RL generator | **21.6** (15–29) | 22.5 | 10.9% | 4.39 bits |
| Random | 6.8 (3–10) | 6.8 | 7.1% | 2.68 bits |

- **Frozen RL − random:** **+14.8 [12.7, 16.9]** unique cells, bootstrap over matched seeds. The frozen generator is ahead in all 10 seeds. Its advantage holds on map seeds it never saw, and it is larger relative to random (×3.2) than in the search runs (×2.2 at 1,000 evaluations).
- **Consistency check:** random's rate on held-out seeds (6.8 per 300) matches its rate in the search runs (24.4 per 1,000, i.e. 7.3 per 300).
- **README:** the study badge and section now show the RQ1–RQ4 results, with the primary contrast stated as inconclusive and the 1,000-evaluation difference as secondary.

## 2026-11-29 — correction: the RQ1 primary contrast is on unique valid failures, and RL wins it

**The error.** DESIGN.md, written before any results (commit 978e093, 2026-10-31), defines RQ1's **primary metric as unique valid failures per 1,000 evaluations**, with the area under the discovery curve (AUC) as a secondary metric. `scripts/report.py`, from the same commit, labelled its RL − best-baseline AUC difference "Primary contrast", and chose the best baseline by mean AUC. The two log entries of 2026-11-29 above, and the README pushed today, repeated that label and called the primary contrast inconclusive. That was wrong.

**The fix.** `report.search_tables` now computes the primary contrast as DESIGN.md defines it: unique valid failures within the budget, with the best baseline chosen by that measure. The AUC difference follows on a line marked secondary.
- **Test:** `test_report_primary_contrast_is_unique_valid_failures_per_budget`. RL finds more unique failures but later, so the two measures disagree in sign. It fails on the old script (which printed "AUC -1.70" as primary) and passes now.

**Corrected result** (report rebuilt):
- **Primary:** RL − CMA-ES (best baseline by mean unique valid failures, 39.7) = **+13.4 [5.8, 21.7]** unique valid failures per 1,000 evaluations. RL is ahead in 9 of 10 seeds, so it wins the primary contrast.
- **Secondary:** AUC, +1.48 [−2.64, 6.53], inconclusive. RL starts slower: it is behind at 250 evaluations (−3.0 [−5.8, −0.4]) and level at 500.
- The README's RQ1 paragraph is corrected. The tables in the entries above are unchanged; only their reading of which contrast is primary was wrong.

**Also found:** DESIGN.md says RQ3 is measured "as clusters in scenario-parameter space plus failure type, and as coverage of the parameter grid", with clustering rules fixed in `avtest/analysis.py` before results. That file does not exist. The report measures RQ3 by unique failure cells (cell plus failure type, `stats.failure_key`) and their entropy only; no clustering was implemented. This is for the author to resolve in the write-up.

## 2026-12-02 — the driver's weak points: zones found in the logs, confirmation rule fixed before any new scene

At the author's request ("Yes, build it"): a list of the frozen driver's weak points, deduced from many runs, then checked on new scenes.

**Exploratory, after the study.** DESIGN.md's preregistered analyses do not include it. The zones below were found by searching the study's logs, so they are hypotheses until the confirmation run.

**`scripts/weak_points.py find`:**
- **Data:** the uniform scenes only, the random-search runs and RQ4's random arm: 13,000 scenes, 312 valid failures (2.40%). Their θ is uniform, so their failure rates are unbiased; the adversaries' scenes crowd where failures are.
- **Features:** curves on the three blocks, lane width, traffic, lane count, event (braking lead, broken-down car in our lane or in another), event distance, trigger time, and for a braking lead its braking and relative speed. Continuous values in thirds of their range, as in the failure-cell grid.
- **One zone per target:** any valid failure, collisions, off-road exits, stuck. A candidate is a combination of one or two feature values with at least 150 scenes and 8 target failures, in which every term earns its place: the zone's 95% Wilson lower bound is above the rate of the same zone without that term. Candidates are ranked by Wilson lower bound over the target's base rate; a zone sharing more than half its scenes with one already picked is skipped.
- **How the rule was chosen:** a first version (up to three terms, no per-term check, any failure only) picked three variants of "3 curves + dense traffic" whose third term was noise: wide lanes did almost as badly as narrow ones. The per-term check and the per-target zones replaced it before any confirmation scene ran.

**Zones** (reports/weak_points.json):

| Zone | Target | Features | In the logs | Base rate |
|---|---|---|---|---|
| z1 | any failure | 3 curves + dense traffic | 8.3% (46/556), ×3.4 | 2.40% |
| z2 | collision | braking lead as fast or faster than us + dense traffic | 3.8% (27/706), ×4.1 | 0.92% |
| z3 | off-road | broken-down car in another lane + 3 lanes | 1.9% (41/2193), ×1.6 | 1.19% |
| z4 | stuck | broken-down car in our lane + dense traffic | 3.1% (23/732), ×11.0 | 0.28% |

Off-road exits are the least concentrated: no zone reaches twice their base rate.

**Confirmation (`confirm`), fixed now:**
- 300 new scenes per zone, θ drawn uniformly inside the zone, on distinct map seeds of a new split, "probe" (200,000 to 210,000, `avtest/seeds.py`), which no earlier run used. Evaluated as the search runs were (SUT, replay, references); logs in `runs/weak_points/z1..z4`.
- **Rule:** a zone is confirmed if P(X ≥ its target failures | Binomial(300, the target's base rate)) < 0.05 / 4.
- `sim.BASE_CONFIG`'s `num_scenarios` now covers the largest split (it stopped at the held-out split's end). rl_s101 evaluations 993 and 998 replayed with the same outcome, mean speed and duration after the change.

**Check:** `confirm --check` (8 scenes per zone, `runs/weak_points_check`) ran in 57 s on the probe maps, and a second start resumed without new scenes. 115 tests pass, 4 of them new (`tests/test_weak_points.py`).

**Run (not started):** `.venv\Scripts\python.exe -m scripts.weak_points confirm`, about 30 min on this PC for 1,200 scenes, resumable by running it again; then `scripts.weak_points report` writes `reports/WEAK_POINTS.md`.

## 2026-12-22 — weak points: two of the four zones confirmed on new scenes

At the author's request ("do the weakpoints"). `scripts.weak_points confirm` ran the 1,200 scenes on this PC in about 35 min, with the zones and the rule committed on 2026-12-02 (0f74fee) and not changed since. 300 scenes per zone on the "probe" maps, the frozen SUT (3aadd71cdda8).

| Zone | Target | Features | In the logs | On 300 new scenes [95% Wilson] | Base rate | p (one-sided) | Verdict (p < 0.0125) |
|---|---|---|---|---|---|---|---|
| z1 | any failure | 3 curves + dense traffic | 8.3% | **8.3%** (25) [5.7, 12.0] | 2.40% | 1.1e-07 | **confirmed**, ×3.5 |
| z2 | collision | braking lead as fast or faster than us + dense traffic | 3.8% | 1.7% (5) [0.7, 3.8] | 0.92% | 0.15 | not confirmed |
| z3 | off-road | broken-down car in another lane + 3 lanes | 1.9% | 2.0% (6) [0.9, 4.3] | 1.19% | 0.15 | not confirmed |
| z4 | stuck | broken-down car in our lane + dense traffic | 3.1% | **1.7%** (5) [0.7, 3.8] | 0.28% | 0.0018 | **confirmed**, ×5.9 |

- **z1** held exactly its rate in the logs. Its 25 failures: 11 collisions, 10 off-road, 4 stuck.
- **z4** is confirmed, at about half its rate in the logs (×5.9 against ×11.0), as expected of a zone picked for its high rate. It rests on 5 stuck episodes, so its size is uncertain.
- **z2 and z3 are not confirmed**, which does not show they are false: with 300 scenes the test could miss an effect as small as z3's (×1.6 in the logs).
- **Not tested by the rule, noted only:** z2 and z4 also fail more often than average whatever the kind of failure (16 of 300 each, 5.3% against 2.40%). Dense traffic is common to z1, z2 and z4.
- Every SUT failure reproduced on replay; 3 of 71 were unavoidable and are not counted.

`reports/WEAK_POINTS.md` holds the French list.
